from fastapi.testclient import TestClient
from harmonifl import cds


def test_historical_icu_feed_observes_hour_24_boundary(monkeypatch):
    monkeypatch.setattr(cds.fl, "load_model", lambda _: {})
    client = TestClient(cds.create_app("unused"))
    pre = {"patient": {"id": "p"}, "encounter": {"id": "i", "partOf": {"reference": "Encounter/h"},
           "period": {"start": "2020-01-01T00:00:00Z"}}, "observations": {"entry": []}}
    entries = pre["observations"]["entry"]
    for person, hour in [("p", "01T23:59:59"), ("other", "02T01:00:00")]:
        entries.append({"resource": {"subject": {"reference": f"Patient/{person}"},
                        "encounter": {"reference": "Encounter/i"}, "status": "final",
                        "effectiveDateTime": f"2020-01-{hour}Z"}})
    url = f"/cds-services/{cds.SERVICE_ID}"
    card = client.post(url, json={"prefetch": pre}).json()["cards"][0]
    assert "available from" in card["summary"]
    entries[0]["resource"]["effectiveDateTime"] = "2020-01-02T00:00:00Z"
    assert "Not enough" in client.post(url, json={"prefetch": pre}).json()["cards"][0]["summary"]
    # Absolute patient URLs and observations without a subject belong to this patient's query.
    for subject in ({"reference": "https://ehr.example/fhir/Patient/p"}, None):
        entries[0]["resource"].pop("subject", None)
        if subject:
            entries[0]["resource"]["subject"] = subject
        assert "Not enough" in client.post(url, json={"prefetch": pre}).json()["cards"][0]["summary"]
