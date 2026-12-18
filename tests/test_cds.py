import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from harmonifl import cds, fl, synth
from harmonifl.adapters import fhir
from harmonifl.omop import load_source_to_concept_map
from harmonifl.vocab import Vocabulary


def test_cds_hooks_card_matches_federated_cohort_features(nodes, tables, frames, tmp_path):
    res = fl.run(nodes, fl.FLConfig(mode="hier", rounds=3, min_k=1, secagg="regional"))
    fl.save_model(tmp_path / "m.npz", res, {"artifact_id": "test", "hospitals": len(nodes), "epsilon_max": None,
                                             "delta": None, "unit_of_privacy": "patient"})
    client = TestClient(cds.create_app(str(tmp_path / "m.npz")))
    assert client.get("/cds-services").json()["services"][0]["hook"] == "patient-view"

    # One cohort patient, rendered as FHIR the way an EHR would send it.
    hid = 1
    row = frames[hid].iloc[0]
    res_fhir = fhir.render(synth.split_by_hospital(tables)[hid], load_source_to_concept_map(Vocabulary()))
    enc = next(e for e in res_fhir["Encounter"] if e["id"] == f"icu-{row.visit_detail_id}")
    pat = next(p for p in res_fhir["Patient"] if p["id"] == enc["subject"]["reference"].split("/")[1])
    obs = [o for o in res_fhir["Observation"] if o["encounter"]["reference"] == f"Encounter/icu-{row.visit_detail_id}"]

    df, info = cds.features_from_fhir(pat, obs, enc)
    cohort_row = frames[hid][frames[hid].visit_detail_id == row.visit_detail_id]
    np.testing.assert_allclose(df[fl.FEATURES].to_numpy(float), cohort_row[fl.FEATURES].to_numpy(float),
                               rtol=1e-6, equal_nan=True)

    body = {"hook": "patient-view", "hookInstance": "x", "context": {"patientId": pat["id"]},
            "prefetch": {"patient": pat, "encounter": enc,
                         "observations": {"resourceType": "Bundle", "entry": [{"resource": o} for o in obs]}}}
    card = client.post(f"/cds-services/{cds.SERVICE_ID}", json=body).json()["cards"][0]
    expected = float(fl.score_frame(fl.load_model(tmp_path / "m.npz"), cohort_row)[0])
    assert card["indicator"] in {"info", "warning", "critical"} and len(card["summary"]) <= 140
    assert f"{expected:.1%}" in card["detail"]
    assert client.post(f"/cds-services/{cds.SERVICE_ID}", json={"prefetch": {}}).status_code == 412
    assert isinstance(pd.Timestamp(info["t0"]), pd.Timestamp)


def _request(pat, enc, obs, now=None):
    body = {"hook": "patient-view", "hookInstance": "x", "context": {"patientId": pat["id"]},
            "prefetch": {"patient": pat, "encounter": enc,
                         "observations": {"resourceType": "Bundle", "entry": [{"resource": o} for o in obs]}}}
    if now:
        body["context"]["now"] = now
    return body


def test_cds_waits_for_hour_24_and_anchors_on_icu_admission(nodes, tables, frames, tmp_path):
    res = fl.run(nodes, fl.FLConfig(mode="hier", rounds=2, min_k=1, secagg="regional"))
    fl.save_model(tmp_path / "m.npz", res, {"artifact_id": "t", "hospitals": len(nodes), "epsilon_max": None,
                                             "delta": None, "unit_of_privacy": "patient"})
    client = TestClient(cds.create_app(str(tmp_path / "m.npz")))
    row = frames[1].iloc[0]
    res_fhir = fhir.render(synth.split_by_hospital(tables)[1], load_source_to_concept_map(Vocabulary()))
    enc = next(e for e in res_fhir["Encounter"] if e["id"] == f"icu-{row.visit_detail_id}")
    pat = next(p for p in res_fhir["Patient"] if p["id"] == enc["subject"]["reference"].split("/")[1])
    obs = [o for o in res_fhir["Observation"] if o["encounter"]["reference"] == f"Encounter/icu-{row.visit_detail_id}"]
    t0 = pd.Timestamp(enc["period"]["start"]).tz_convert(None)
    url = f"/cds-services/{cds.SERVICE_ID}"

    early = client.post(url, json=_request(pat, enc, obs, now=str(t0 + pd.Timedelta(hours=3)))).json()["cards"][0]
    assert "available from" in early["summary"] and early["indicator"] == "info"
    late = client.post(url, json=_request(pat, enc, obs, now=str(t0 + pd.Timedelta(hours=30)))).json()["cards"][0]
    assert "risk" in late["summary"] and "%" in late["summary"]
    assert "ICU encounter" == cds.features_from_fhir(pat, obs, enc)[1]["anchor"]

    # Hospital encounter with an ICU location entry: anchored on the ICU location's start.
    hosp = {"resourceType": "Encounter", "period": {"start": str(t0 - pd.Timedelta(hours=10)) + "+00:00"},
            "location": [{"location": {"display": "Ward 4B"}, "period": {"start": str(t0 - pd.Timedelta(hours=10)) + "+00:00"}},
                         {"location": {"display": "Medical ICU"}, "period": {"start": str(t0) + "+00:00"}}]}
    df_loc, info_loc = cds.features_from_fhir(pat, obs, hosp)
    df_icu, _ = cds.features_from_fhir(pat, obs, enc)
    assert info_loc["anchor"] == "ICU location"
    np.testing.assert_allclose(df_loc[fl.FEATURES].to_numpy(float), df_icu[fl.FEATURES].to_numpy(float), equal_nan=True)

    # Plain hospital encounter: falls back to its start and says so on the card.
    plain = {"resourceType": "Encounter", "period": {"start": str(t0) + "+00:00"}}
    card = client.post(url, json=_request(pat, plain, obs)).json()["cards"][0]
    assert "may be hospital admission" in card["detail"]
