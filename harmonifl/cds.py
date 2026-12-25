"""HL7 CDS Hooks service: a released HarmoniFL model scores ICU mortality risk on `patient-view`.

The EHR sends FHIR R4 data (prefetch: Patient, the ICU Encounter, Observations); the service
builds exactly the features the federated cohort used (first 24 h of the ICU stay, same LOINC
codes, UCUM conversions and plausibility filter) and returns one CDS card. No data is stored.
Indicator thresholds (10% / 30%) are illustrative, not clinically validated.
"""
from __future__ import annotations

import uuid

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from . import fl
from .cohort import AGGS, FEATURES
from .vocab import BY_LOINC, MEASURES, normalize

SERVICE_ID = "harmonifl-icu-mortality"
LOINC = "http://loinc.org"
MAPPED = {"final", "amended", "corrected"}


def discovery() -> dict:
    codes = ",".join(f"{LOINC}|{m.loinc}" for m in MEASURES)
    return {"services": [{
        "hook": "patient-view", "id": SERVICE_ID, "title": "ICU mortality risk (HarmoniFL research prototype)",
        "description": "In-hospital mortality risk from the first 24 h of the ICU stay; model trained by "
                       "privacy-preserving federated learning. Not for clinical use.",
        "prefetch": {"patient": "Patient/{{context.patientId}}", "encounter": "Encounter/{{context.encounterId}}",
                     "observations": f"Observation?patient={{{{context.patientId}}}}&code={codes}"}}]}


def _utc(value: str) -> pd.Timestamp:
    return pd.Timestamp(value).tz_convert(None) if pd.Timestamp(value).tzinfo else pd.Timestamp(value)


ICU_WORDS = ("icu", "intensive care", "critical care")


def icu_admission(encounter: dict | None, first_observation: pd.Timestamp | None) -> tuple[pd.Timestamp, str]:
    """When did this ICU stay start? Training anchored every patient at ICU admission.

    1. An Encounter with `partOf` is an ICU stay inside a hospital stay (how HarmoniFL renders it).
    2. Otherwise the earliest `location` entry whose location or physical type mentions an ICU.
    3. Otherwise the encounter start, which may be the *hospital* admission (flagged in the card).
    4. Otherwise the first observation.
    """
    enc = encounter or {}
    start = enc.get("period", {}).get("start")
    if enc.get("partOf") and start:
        return _utc(start), "ICU encounter"
    icu_starts = []
    for loc in enc.get("location", []):
        text = " ".join([str(loc.get("location", {}).get("display", "")),
                         str(loc.get("physicalType", {}).get("text", "")),
                         " ".join(str(c.get("display", "")) for c in loc.get("physicalType", {}).get("coding", []))])
        if any(w in text.lower() for w in ICU_WORDS) and loc.get("period", {}).get("start"):
            icu_starts.append(_utc(loc["period"]["start"]))
    if icu_starts:
        return min(icu_starts), "ICU location"
    if start:
        return _utc(start), "encounter start (may be hospital admission)"
    return (first_observation if first_observation is not None else pd.Timestamp.now()), "first observation"


def features_from_fhir(patient: dict, observations: list[dict], encounter: dict | None = None,
                       window_hours: int = 24) -> tuple[pd.DataFrame, dict]:
    rows = []
    for o in observations:
        q = o.get("valueQuantity")
        code = next((c.get("code") for c in o.get("code", {}).get("coding", []) if c.get("system") == LOINC), None)
        if o.get("status") not in MAPPED or q is None or code not in BY_LOINC:
            continue
        m = BY_LOINC[code]
        value, ucum = normalize(m.key, float(q["value"]), q.get("code") or q.get("unit"))
        if ucum is not None and m.plausible[0] <= value <= m.plausible[1]:
            rows.append((m.key, _utc(o["effectiveDateTime"]), value))
    obs = pd.DataFrame(rows, columns=["key", "t", "v"])
    t0, anchor = icu_admission(encounter, obs.t.min() if len(obs) else None)
    obs["t"] = pd.to_datetime(obs["t"])
    obs = obs[(obs.t >= t0) & (obs.t < t0 + pd.Timedelta(hours=window_hours))]
    rec = dict.fromkeys(FEATURES, np.nan)
    rec["age"] = float(t0.year - int(patient["birthDate"][:4])) if patient.get("birthDate") else np.nan
    rec["male"] = 1.0 if patient.get("gender") == "male" else 0.0
    for key, g in obs.groupby("key"):
        for agg in AGGS:
            rec[f"{key}_{agg}"] = float(getattr(g.v, agg)())
    for m in MEASURES:
        rec[f"{m.key}_missing"] = float(np.isnan(rec[f"{m.key}_mean"]))
    present = sum(not np.isnan(rec[f"{m.key}_mean"]) for m in MEASURES)
    return pd.DataFrame([rec]), {"t0": str(t0), "anchor": anchor, "observations_used": int(len(obs)),
                                 "measures_present": present, "window_hours": window_hours}


def card(p: float, info: dict, model: dict) -> dict:
    indicator = "critical" if p >= 0.30 else "warning" if p >= 0.10 else "info"
    eps = model.get("epsilon_max")
    privacy = (f"patient-level ({eps:.1f}, {model['delta']:g})-differential privacy" if eps
               else "no differential privacy")
    detail = (f"**Estimated in-hospital mortality risk: {p:.1%}**\n\n"
              f"- Inputs: {info['measures_present']} of {len(MEASURES)} measurements, "
              f"{info['observations_used']} observations in the first 24 h of the ICU stay (from {info['t0']}).\n"
              f"- Model: {model['kind']} trained across {model['hospitals']} hospitals by hierarchical federated "
              f"learning with secure aggregation and {privacy} (`{model['artifact_id']}`).\n"
              "- Research prototype: not validated for clinical use; trained on data that may not "
              "represent this patient population.")
    if info.get("anchor") not in ("ICU encounter", "ICU location"):
        detail += (f"\n- ICU admission time was taken from the {info.get('anchor')}; if that is not when the "
                   "ICU stay began, the 24-hour window and the risk are misaligned.")
    return {"uuid": str(uuid.uuid4()), "summary": f"ICU mortality risk {p:.0%} (research prototype, not for clinical use)",
            "indicator": indicator, "detail": detail, "source": {"label": "HarmoniFL research prototype"}}


def create_app(model_path: str) -> FastAPI:
    model = fl.load_model(model_path)
    app = FastAPI(title="HarmoniFL CDS Hooks service")
    # Browser-based EHR simulators (e.g. the CDS Hooks sandbox) call the service from the page.
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/cds-services")
    def services() -> dict:
        return discovery()

    @app.post(f"/cds-services/{SERVICE_ID}")
    def patient_view(request: dict) -> dict:
        pre = request.get("prefetch") or {}
        if not pre.get("patient") or pre.get("observations") is None:
            raise HTTPException(status_code=412, detail="prefetch must include patient and observations")
        patient_id = pre["patient"].get("id")
        enc = pre.get("encounter") or {}
        if patient_id and enc.get("subject", {}).get("reference", f"Patient/{patient_id}") != f"Patient/{patient_id}":
            raise HTTPException(status_code=412, detail="Patient and encounter do not match")
        obs = [e["resource"] for e in pre["observations"].get("entry", [])]
        if patient_id:
            # Another patient's observation is dropped; one with no subject came from this patient's query.
            obs = [o for o in obs if f"/{o.get('subject', {}).get('reference', f'Patient/{patient_id}')}"
                   .endswith(f"/Patient/{patient_id}")]
        if enc.get("partOf") and enc.get("id"):
            obs = [o for o in obs if o.get("encounter", {}).get("reference") == f"Encounter/{enc['id']}"]
        df, info = features_from_fhir(pre["patient"], obs, pre.get("encounter"))
        # The model only ever saw patients at hour 24 of their ICU stay: no score before then.
        # Historical feeds may end before hour 24. Wall time is not evidence
        # that the observation window was completed.
        now = request.get("context", {}).get("now")
        times = [_utc(o["effectiveDateTime"]) for o in obs
                 if o.get("effectiveDateTime") and o.get("status") in MAPPED]
        now = _utc(now) if now else max(times, default=pd.Timestamp(info["t0"]))
        ready_at = pd.Timestamp(info["t0"]) + pd.Timedelta(hours=info["window_hours"])
        if now < ready_at:
            return {"cards": [{"summary": f"ICU mortality risk available from {ready_at:%Y-%m-%d %H:%M} UTC "
                                          "(after 24 h in the ICU)",
                               "indicator": "info", "detail": f"ICU admission: {info['t0']} ({info['anchor']}). "
                               f"{info['measures_present']} of {len(MEASURES)} measurements so far.",
                               "source": {"label": "HarmoniFL research prototype"}}]}
        if info["measures_present"] < 5:
            return {"cards": [{"summary": "Not enough ICU data in the first 24 h to estimate risk",
                               "indicator": "info", "source": {"label": "HarmoniFL research prototype"}}]}
        return {"cards": [card(float(fl.score_frame(model, df)[0]), info, model)]}

    return app
