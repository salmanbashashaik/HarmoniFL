import duckdb
import numpy as np
import pandas as pd

from harmonifl import synth
from harmonifl.adapters import eicu, fhir
from harmonifl.omop import load_source_to_concept_map
from harmonifl.vocab import Vocabulary


def test_generator_is_deterministic_and_eicu_shaped(tables):
    again = synth.generate(synth.SynthConfig(seed=3, regions={"Midwest": 2, "South": 2, "West": 1},
                                             n_unknown_region=0, stays_per_hospital=(150, 250)))
    pd.testing.assert_frame_equal(tables["lab"], again["lab"])
    assert {"patientunitstayid", "uniquepid", "hospitalid", "hospitaldischargestatus"} <= set(tables["patient"])
    last = tables["patient"].groupby("uniquepid").cumcount(ascending=False) == 0
    assert not (tables["patient"].hospitaldischargestatus.eq("Expired") & ~last).any()


def test_unmapped_measurement_keeps_raw_value_without_canonical_unit():
    keys = pd.Series([None, "glucose"], index=[4, 9])
    values = pd.Series([7.0, 7.0], index=keys.index)
    units = pd.Series(["mmol/L", "mmol/L"], index=keys.index)
    converted, canonical = eicu.normalize_values(keys, values, units)
    assert converted.loc[4] == 7.0 and pd.isna(canonical.loc[4])
    assert np.isclose(converted.loc[9], 7.0 * 18.016) and canonical.loc[9] == "mg/dL"


def test_si_units_are_converted(tables):
    vocab, stcm = Vocabulary(), load_source_to_concept_map(Vocabulary())
    si = synth.generate(synth.SynthConfig(seed=3, regions={"Midwest": 1}, n_unknown_region=0,
                                          si_unit_hospital_rate=1.0, stays_per_hospital=(150, 160)))
    node = synth.split_by_hospital(si)[1]
    m = eicu.to_omop(node, vocab, stcm)["measurement"]
    creat = m[m.measurement_source_value == "creatinine"]
    assert (creat.unit_source_value == "umol/L").all()
    raw = creat.value_source_value.astype(float)
    np.testing.assert_allclose(creat.value_as_number, raw / 88.42)
    assert (creat.unit_concept_id == vocab.unit_id("mg/dL")).all()


def test_fhir_path_equals_eicu_path(tables):
    vocab = Vocabulary()
    stcm = load_source_to_concept_map(vocab)
    node = synth.split_by_hospital(tables)[1]
    res = fhir.render(node, stcm, local_codes=True)
    assert any(o["status"] == "entered-in-error" for o in res["Observation"])
    a = fhir.to_omop(res, vocab, stcm, care_site_id=1)["measurement"]
    b = eicu.to_omop(node, vocab, stcm)["measurement"]
    key = ["person_id", "measurement_concept_id", "measurement_datetime"]
    a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
    assert (a[key].values == b[key].values).all()
    np.testing.assert_allclose(a.value_as_number, b.value_as_number)


def test_fhir_resources_validate_as_r4(tables):
    from fhir.resources.R4B.encounter import Encounter
    from fhir.resources.R4B.observation import Observation
    from fhir.resources.R4B.patient import Patient
    stcm = load_source_to_concept_map(Vocabulary())
    res = fhir.render(synth.split_by_hospital(tables)[2], stcm)
    for cls, rtype in ((Patient, "Patient"), (Encounter, "Encounter"), (Observation, "Observation")):
        for r in res[rtype][:100]:
            cls.model_validate(r)


# eICU ethnicity string -> (race_concept_id, ethnicity_concept_id), as the HL7 FHIR-to-OMOP guide maps the OMB
# category each names. Written out here, not taken from the adapters, so a wrong entry there fails.
EICU_RACE_ETHNICITY = {"Caucasian": (8527, 0), "African American": (8516, 0), "Asian": (8515, 0),
                       "Native American": (8657, 0), "Hispanic": (0, 38003563), "Other/Unknown": (0, 0)}


def test_race_and_ethnicity_reach_omop_by_both_paths(tables):
    """eICU's one ethnicity field -> OMOP race and ethnicity concepts. A FHIR site sends it as US Core extensions
    (valid R4) and ends up with the same concepts and source value."""
    from fhir.resources.R4B.patient import Patient
    vocab = Vocabulary()
    stcm = load_source_to_concept_map(vocab)
    node = dict(synth.split_by_hospital(tables)[1])
    values = [*EICU_RACE_ETHNICITY, None]  # None: a blank, as DuckDB reads one from eICU's CSV files
    node["patient"] = node["patient"].assign(ethnicity=[values[i % len(values)] for i in range(len(node["patient"]))])
    a = eicu.to_omop(node, vocab, stcm)["person"]
    assert set(a.race_source_value.dropna()) == set(EICU_RACE_ETHNICITY) and a.race_source_value.isna().any()
    assert list(zip(a.race_concept_id, a.ethnicity_concept_id)) == \
        [EICU_RACE_ETHNICITY.get(s, (0, 0)) for s in a.race_source_value]

    res = fhir.render(node, stcm)
    for p in res["Patient"]:
        Patient.model_validate(p)
        for e in p.get("extension", []):  # US Core's shape, which the R4 models don't check: no value of its
            subs = [s["url"] for s in e["extension"]]  # own (FHIR's ext-1), and exactly one text
            assert not any(k.startswith("value") for k in e) and subs.count("text") == 1, e
    b = fhir.to_omop(res, vocab, stcm, care_site_id=1)["person"]
    cols = ["person_id", "race_concept_id", "ethnicity_concept_id", "race_source_value"]
    pd.testing.assert_frame_equal(a[cols].sort_values("person_id").reset_index(drop=True),
                                  b[cols].sort_values("person_id").reset_index(drop=True), check_dtype=False)


def test_fhir_race_and_ethnicity_follow_the_fhir_to_omop_guide(tables):
    """US Core extensions a FHIR site could send that eICU never gives: several races are "More than one race",
    null flavors (UNK, ASKU) and other code systems name no category, and the OMB categories eICU has no value
    for (2076-8, 2186-5) map to their OMOP concepts."""
    vocab = Vocabulary()
    stcm = load_source_to_concept_map(vocab)
    res = fhir.render(synth.split_by_hospital(tables)[1], stcm)
    null = "http://terminology.hl7.org/CodeSystem/v3-NullFlavor"

    def ext(kind, *codes, system=fhir.OMB, text=None):
        parts = [{"url": "ombCategory", "valueCoding": {"system": system, "code": c}} for c in codes]
        return {"url": fhir.US_CORE + kind, "extension": parts + [{"url": "text", "valueString": text or kind}]}
    cases = [  # extensions -> (race_concept_id, ethnicity_concept_id, race_source_value)
        ([ext("race", "2028-9", "2106-3", text="Asian, White")], (1546847, 0, "Asian, White")),
        ([ext("race", "UNK", system=null, text="Unknown")], (0, 0, "Unknown")),
        ([ext("race", "2106-3", system="http://hospital.example.org/race")], (0, 0, "race")),
        ([ext("race", "2076-8"), ext("ethnicity", "2186-5")], (8557, 38003564, "race")),
        ([ext("ethnicity", "2135-2"), ext("race", "1002-5")], (8657, 38003563, "race")),
        ([ext("race", "2054-5"), ext("ethnicity", "ASKU", system=null)], (8516, 0, "race")),
        ([], (0, 0, None)),
    ]
    for p, (extensions, _) in zip(res["Patient"], cases):
        p["extension"] = extensions
    person = fhir.to_omop(res, vocab, stcm, care_site_id=1)["person"]
    got = [(r, e, None if pd.isna(s) else s)
           for r, e, s in zip(person.race_concept_id, person.ethnicity_concept_id, person.race_source_value)]
    assert got[:len(cases)] == [want for _, want in cases]


def test_athena_swap(tmp_path):
    vocab = Vocabulary()
    rows = [(3016723, "LOINC", "2160-0", "S"), (8840, "UCUM", "mg/dL", "S")]
    pd.DataFrame(rows, columns=["concept_id", "vocabulary_id", "concept_code", "standard_concept"]).to_csv(
        tmp_path / "CONCEPT.csv", sep="\t", index=False)
    missing = vocab.load_athena(tmp_path / "CONCEPT.csv")
    assert vocab.measure_id("creatinine") == 3016723 and vocab.unit_id("mg/dL") == 8840
    assert ("LOINC", "2345-7") in missing  # not in the fake file: keeps its local id


def test_node_dbs_hold_only_their_hospital(network):
    for i in network:
        con = duckdb.connect(i.db_path, read_only=True)
        assert con.execute("SELECT count(DISTINCT care_site_id) FROM visit_detail").fetchone()[0] == 1
        con.close()


def test_harmonize_eicu_directory_like_physionet(tables, tmp_path):
    """The real-data path: one eICU-style directory -> staged Parquet -> one OMOP DB per hospital."""
    from harmonifl import cohort
    from harmonifl.network import build_network_from_eicu
    synth.write_eicu_tables(tables, tmp_path / "eicu")
    infos = build_network_from_eicu(tmp_path / "eicu", tmp_path / "net", min_stays=1)
    assert len(infos) == tables["hospital"].shape[0]
    con = duckdb.connect(infos[0].db_path, read_only=True)
    df = cohort.build(con, Vocabulary())
    assert len(df) > 50 and df.label.isin([0, 1]).all()


def test_real_path_keeps_only_study_labs_and_hourly_vitals(tables, tmp_path):
    from harmonifl.network import build_network_from_eicu
    t = {k: v.copy() for k, v in tables.items()}
    extra = t["lab"].head(50).assign(labname="troponin - I")  # out-of-scope lab name
    t["lab"] = pd.concat([t["lab"], extra])
    t["lab"].loc[t["lab"].index[:20], "labmeasurenamesystem"] = None  # missing units, as in real eICU
    synth.write_eicu_tables(t, tmp_path / "eicu")
    infos = build_network_from_eicu(tmp_path / "eicu", tmp_path / "net", min_stays=1)
    con = duckdb.connect(infos[0].db_path, read_only=True)
    names = {r[0] for r in con.execute("SELECT DISTINCT measurement_source_value FROM measurement").fetchall()}
    assert "troponin - I" not in names
    off_grid = con.execute("""
        SELECT count(*) FROM measurement m JOIN visit_detail v USING (visit_detail_id)
        WHERE m.measurement_source_value = 'heartrate'
          AND date_diff('minute', v.visit_detail_start_datetime, m.measurement_datetime) % 60 <> 0""").fetchone()[0]
    assert off_grid == 0  # vitals binned to hourly medians relative to ICU admission
    assert con.execute("SELECT count(*) FROM measurement WHERE unit_concept_id = 0 "
                       "AND measurement_concept_id <> 0").fetchone()[0] == 0
