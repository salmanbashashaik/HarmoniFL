"""FHIR R4 <-> HarmoniFL.

`render` turns a hospital's eICU-schema tables into FHIR R4 resources (Patient, Encounter,
Observation), so some simulated hospitals expose FHIR instead of eICU tables while ground
truth is kept. `to_omop` ingests FHIR into the OMOP subset, following the HL7 FHIR-to-OMOP
(Vulcan) guidance used here:
  - only Observations with status final/amended/corrected are mapped;
  - LOINC codings are preferred; local codings go through source_to_concept_map;
  - valueQuantity UCUM codes drive unit normalisation;
  - an Encounter with `partOf` is an ICU stay (visit_detail), otherwise a hospital stay;
  - a Patient's US Core race and ethnicity extensions give race_concept_id and ethnicity_concept_id
    from their OMB categories, and race_source_value from the race extension's text.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from .. import vocab as V
from ..omop import person_id
from .eicu import EICU_ETHNICITY, EICU_RACE, GENDER, IMPLICIT_VITAL_UNITS, OMOP_TYPE_EHR, VITAL_APERIODIC, \
    VITAL_PERIODIC, _age_years, normalize_values, stay_times

LOINC = "http://loinc.org"
UCUM = "http://unitsofmeasure.org"
US_CORE = "http://hl7.org/fhir/us/core/StructureDefinition/us-core-"
OMB = "urn:oid:2.16.840.1.113883.6.238"  # CDC Race & Ethnicity: the code system of US Core's OMB categories
LOCAL_SYSTEM = "http://hospital.example.org/lab-codes"
EICU_TO_UCUM = {"mg/dL": "mg/dL", "mmol/L": "mmol/L", "K/mcL": "10*3/uL", "g/dL": "g/dL", "%": "%",
                "umol/L": "umol/L", "g/L": "g/L"}
LOCAL_CODES = {"lactate": "LACT", "creatinine": "CREA"}
MAPPED_STATUSES = {"final", "amended", "corrected"}


def _iso(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%S+00:00")  # FHIR requires a zone when time is given


def _dt(values) -> pd.DatetimeIndex:
    return pd.to_datetime(values, utc=True).tz_convert(None)


def render(tables: dict[str, pd.DataFrame], stcm: pd.DataFrame, local_codes: bool = False,
           error_rate: float = 0.02, seed: int = 0) -> dict[str, list[dict]]:
    """eICU-schema tables -> FHIR R4 resources. `error_rate` adds entered-in-error duplicates."""
    rng = np.random.default_rng(seed)
    patient = tables["patient"]
    patient = patient[_age_years(patient.age).notna()]
    times = stay_times(patient).set_index("patientunitstayid")
    hid = int(tables["hospital"].hospitalid.iloc[0])

    patients, encounters, seen_hss = {}, [], set()
    for p in patient.itertuples():
        t = times.loc[p.patientunitstayid]
        if p.uniquepid not in patients:
            yob = int(p.hospitaldischargeyear) - int(_age_years(pd.Series([p.age])).iloc[0])
            patients[p.uniquepid] = {
                "resourceType": "Patient", "id": f"p{t.person_id}",
                "identifier": [{"system": "urn:eicu:uniquepid", "value": p.uniquepid}],
                "gender": {"Male": "male", "Female": "female"}.get(p.gender, "unknown"),
                "birthDate": f"{yob:04d}",
            }
            if isinstance(p.ethnicity, str) and p.ethnicity:
                patients[p.uniquepid]["extension"] = _race_ethnicity(p.ethnicity)
        if p.hospitaldischargestatus == "Expired":
            patients[p.uniquepid]["deceasedDateTime"] = _iso(t.hosp_discharge)
        if t.hss not in seen_hss:
            seen_hss.add(t.hss)
            hosp_enc = {
                "resourceType": "Encounter", "id": f"hss-{t.hss}", "status": "finished",
                "class": {"system": "http://terminology.hl7.org/CodeSystem/v3-ActCode", "code": "IMP"},
                "subject": {"reference": f"Patient/p{t.person_id}"},
                "period": {"start": _iso(t.hosp_admit), "end": _iso(t.hosp_discharge)},
                "serviceProvider": {"reference": f"Organization/h{hid}"},
            }
            if isinstance(p.hospitaldischargelocation, str) and p.hospitaldischargelocation:
                hosp_enc["hospitalization"] = {"dischargeDisposition": {"text": p.hospitaldischargelocation}}
            encounters.append(hosp_enc)
        encounters.append({
            "resourceType": "Encounter", "id": f"icu-{p.patientunitstayid}", "status": "finished",
            "class": {"system": "http://terminology.hl7.org/CodeSystem/v3-ActCode", "code": "IMP"},
            "type": [{"text": "ICU"}], "subject": {"reference": f"Patient/p{t.person_id}"},
            "partOf": {"reference": f"Encounter/hss-{t.hss}"},
            "period": {"start": _iso(t.unit_admit), "end": _iso(t.unit_discharge)},
        })

    pid_of, admit_of = times.person_id.to_dict(), times.unit_admit.to_dict()
    lab_keys = stcm[stcm.source_vocabulary_id == "EICU_LAB"].set_index("source_code").key
    vital_keys = stcm[stcm.source_vocabulary_id == "EICU_VITAL"].set_index("source_code").key
    lab = tables["lab"][tables["lab"].patientunitstayid.isin(times.index)]
    lab = lab.assign(key=lab.labname.map(lab_keys)).dropna(subset=["key"])  # unnamed codes are not exported
    lab = lab.assign(ucum=lab.labmeasurenamesystem.map(lambda u: EICU_TO_UCUM.get(u, u)),
                     offset=lab.labresultoffset, value=lab.labresult, source=lab.labname, category="laboratory")
    vit = []
    for table, cols in (("vitalPeriodic", VITAL_PERIODIC), ("vitalAperiodic", VITAL_APERIODIC)):
        df = tables[table][tables[table].patientunitstayid.isin(times.index)]
        long = df.melt(id_vars=["patientunitstayid", "observationoffset"],
                       value_vars=[c for c in cols if c in df.columns], var_name="source").dropna(subset=["value"])
        vit.append(long.assign(key=long.source.map(vital_keys), offset=long.observationoffset))
    vit = pd.concat(vit, ignore_index=True)
    vit = vit.assign(ucum=vit.key.map(IMPLICIT_VITAL_UNITS), category="vital-signs")
    cols = ["patientunitstayid", "key", "offset", "value", "ucum", "source", "category"]
    rows = pd.concat([lab[cols], vit[cols]], ignore_index=True)
    when = rows.patientunitstayid.map(admit_of) + pd.to_timedelta(rows.offset, unit="min")
    rows = rows.assign(when=when.dt.strftime("%Y-%m-%dT%H:%M:%S+00:00"), pid=rows.patientunitstayid.map(pid_of))
    obs = [_observation(r, local_codes and r.category == "laboratory") for r in rows.itertuples()]
    n_err = int(error_rate * len(obs))
    for i in (rng.choice(len(obs), n_err, replace=False) if n_err else []):
        bad = json.loads(json.dumps(obs[i]))
        bad["status"] = "entered-in-error"
        bad["valueQuantity"]["value"] *= 1000
        obs.append(bad)
    for i, o in enumerate(obs):
        o["id"] = f"obs-{hid}-{i}"
    return {"Patient": list(patients.values()), "Encounter": encounters, "Observation": obs}


def _observation(r, local_codes: bool) -> dict:
    m = V.BY_KEY[r.key]
    if local_codes and r.key in LOCAL_CODES:
        coding = [{"system": LOCAL_SYSTEM, "code": LOCAL_CODES[r.key]}]
    else:
        coding = [{"system": LOINC, "code": m.loinc, "display": m.name}]
    return {
        "resourceType": "Observation", "status": "final",
        "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                  "code": r.category}]}],
        "code": {"coding": coding, "text": r.source},
        "subject": {"reference": f"Patient/p{r.pid}"},
        "encounter": {"reference": f"Encounter/icu-{r.patientunitstayid}"},
        "effectiveDateTime": r.when,
        "valueQuantity": {"value": float(r.value), "unit": r.ucum, "system": UCUM, "code": r.ucum},
    }


def _us_core(kind: str, omb: dict[str, tuple[int, str]], code: str | None, text: str) -> dict:
    """A US Core race or ethnicity extension: its OMB category, if there is one, and the text US Core requires."""
    coding = {"system": OMB, "code": code, "display": omb[code][1]} if code else None
    parts = [{"url": "ombCategory", "valueCoding": coding}] if coding else []
    return {"url": US_CORE + kind, "extension": parts + [{"url": "text", "valueString": text}]}


def _race_ethnicity(source: str) -> list[dict]:
    """eICU's one `ethnicity` string as US Core extensions. The string is the race extension's text, which
    `to_omop` keeps as race_source_value, as the eICU path does; "Hispanic" also gets an ethnicity extension."""
    out = [_us_core("race", V.OMB_RACE, EICU_RACE.get(source), source)]
    if source in EICU_ETHNICITY:
        out.append(_us_core("ethnicity", V.OMB_ETHNICITY, EICU_ETHNICITY[source], source))
    return out


def _omb_categories(patient: dict, kind: str, omb: dict[str, tuple[int, str]]) -> tuple[list[int], str | None]:
    """OMOP concepts of the OMB categories in a Patient's US Core race or ethnicity extension, and its text.
    Other codes, such as UNK and ASKU, name no category, so they map to nothing (FHIR-to-OMOP guide)."""
    parts = [s for e in patient.get("extension", []) if e.get("url") == US_CORE + kind
             for s in e.get("extension", [])]
    codes = {s["valueCoding"].get("code") for s in parts
             if s.get("url") == "ombCategory" and s["valueCoding"].get("system") == OMB}
    text = next((s.get("valueString") for s in parts if s.get("url") == "text"), None)
    return sorted({omb[c][0] for c in codes if c in omb}), text


def write_ndjson(resources: dict[str, list[dict]], outdir: str | pathlib.Path) -> None:
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for rtype, items in resources.items():
        with open(outdir / f"{rtype}.ndjson", "w") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")


def read_ndjson(indir: str | pathlib.Path) -> dict[str, list[dict]]:
    indir = pathlib.Path(indir)
    out = {}
    for rtype in ("Patient", "Encounter", "Observation"):
        with open(indir / f"{rtype}.ndjson") as f:
            out[rtype] = [json.loads(line) for line in f if line.strip()]
    return out


def _ref_id(ref: str) -> int:
    return int(ref.split("/")[-1].split("-")[-1])


def to_omop(resources: dict[str, list[dict]], vocab: V.Vocabulary, stcm: pd.DataFrame,
            care_site_id: int) -> dict[str, pd.DataFrame]:
    gender = {"male": GENDER["Male"], "female": GENDER["Female"]}
    pats = resources["Patient"]
    pid = {p["id"]: person_id(p["identifier"][0]["value"]) for p in pats}
    race = [_omb_categories(p, "race", V.OMB_RACE) for p in pats]
    ethnicity = [_omb_categories(p, "ethnicity", V.OMB_ETHNICITY)[0] for p in pats]
    person = pd.DataFrame({
        "person_id": [pid[p["id"]] for p in pats],
        "gender_concept_id": [gender.get(p.get("gender"), 0) for p in pats],
        "year_of_birth": [int(p["birthDate"][:4]) for p in pats],
        # FHIR-to-OMOP guide: one category is its concept; several races are "More than one race" (each race
        # would also be an observation, a table this subset doesn't have); none, or several ethnicities, are 0
        "race_concept_id": [c[0] if len(c) == 1 else V.STANDARD["race_more_than_one"][0] if c else 0
                            for c, _ in race],
        "ethnicity_concept_id": [c[0] if len(c) == 1 else 0 for c in ethnicity],
        "care_site_id": care_site_id,
        "person_source_value": [p["identifier"][0]["value"] for p in pats],
        "gender_source_value": [p.get("gender") for p in pats], "race_source_value": [t for _, t in race],
    })
    dead = [p for p in pats if "deceasedDateTime" in p]
    dts = _dt([p["deceasedDateTime"] for p in dead])
    death = pd.DataFrame({"person_id": [pid[p["id"]] for p in dead], "death_date": dts.date,
                          "death_datetime": dts, "death_type_concept_id": OMOP_TYPE_EHR})

    hosp = [e for e in resources["Encounter"] if "partOf" not in e]
    icu = [e for e in resources["Encounter"] if "partOf" in e]

    def periods(encs):
        return _dt([e["period"]["start"] for e in encs]), _dt([e["period"]["end"] for e in encs])
    hs, he = periods(hosp)
    visit = pd.DataFrame({
        "visit_occurrence_id": [_ref_id(e["id"]) for e in hosp],
        "person_id": [pid[e["subject"]["reference"].split("/")[1]] for e in hosp],
        "visit_concept_id": V.STANDARD["visit_inpatient"][0],
        "visit_start_date": hs.date, "visit_start_datetime": hs, "visit_end_date": he.date, "visit_end_datetime": he,
        "visit_type_concept_id": OMOP_TYPE_EHR, "care_site_id": care_site_id,
        "visit_source_value": [e["id"] for e in hosp],
        "discharged_to_source_value": [e.get("hospitalization", {}).get("dischargeDisposition", {}).get("text")
                                       for e in hosp],
    })
    s, e_ = periods(icu)
    detail = pd.DataFrame({
        "visit_detail_id": [_ref_id(e["id"]) for e in icu],
        "person_id": [pid[e["subject"]["reference"].split("/")[1]] for e in icu],
        "visit_detail_concept_id": V.STANDARD["visit_icu"][0],
        "visit_detail_start_date": s.date, "visit_detail_start_datetime": s,
        "visit_detail_end_date": e_.date, "visit_detail_end_datetime": e_,
        "visit_detail_type_concept_id": OMOP_TYPE_EHR, "care_site_id": care_site_id,
        "visit_detail_source_value": [e["id"] for e in icu],
        "visit_occurrence_id": [_ref_id(e["partOf"]["reference"]) for e in icu],
    })
    visit_of = dict(zip(detail.visit_detail_id, detail.visit_occurrence_id))

    local = stcm[stcm.source_vocabulary_id == "LOCAL_FHIR"].set_index("source_code").key
    obs = [o for o in resources["Observation"] if o.get("status") in MAPPED_STATUSES]
    keys, source = [], []
    for o in obs:
        codings = o["code"]["coding"]
        loinc = next((c["code"] for c in codings if c.get("system") == LOINC), None)
        if loinc in V.BY_LOINC:
            keys.append(V.BY_LOINC[loinc].key)
        else:
            keys.append(local.get(codings[0]["code"]))
        source.append(o["code"].get("text") or codings[0]["code"])
    keys = pd.Series(keys, dtype=object)
    raw = pd.Series([o["valueQuantity"]["value"] for o in obs], dtype=float)
    units = pd.Series([o["valueQuantity"].get("code") for o in obs], dtype=object)
    value, ucum = normalize_values(keys, raw, units)
    stays = [_ref_id(o["encounter"]["reference"]) for o in obs]
    when = _dt([o["effectiveDateTime"] for o in obs])
    measurement = pd.DataFrame({
        "measurement_id": np.arange(len(obs)) + 1,
        "person_id": [pid[o["subject"]["reference"].split("/")[1]] for o in obs],
        "measurement_concept_id": [vocab.measure_id(k) if isinstance(k, str) else 0 for k in keys],
        "measurement_date": when.date, "measurement_datetime": when,
        "measurement_type_concept_id": OMOP_TYPE_EHR, "value_as_number": value.values,
        "unit_concept_id": [vocab.unit_id(u) if isinstance(u, str) else 0 for u in ucum],
        "visit_occurrence_id": [visit_of.get(s_) for s_ in stays], "visit_detail_id": stays,
        "measurement_source_value": source, "unit_source_value": units.values,
        "value_source_value": raw.astype(str).values,
    })
    care_site = pd.DataFrame({"care_site_id": [care_site_id], "care_site_name": [f"hospital {care_site_id}"],
                              "care_site_source_value": [str(care_site_id)]})
    return {"care_site": care_site, "person": person, "visit_occurrence": visit, "visit_detail": detail,
            "measurement": measurement, "death": death}
