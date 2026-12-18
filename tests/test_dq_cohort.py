import duckdb
import pytest

from harmonifl import dq, synth
from harmonifl.network import build_network
from harmonifl.vocab import Vocabulary


def test_labels_match_ground_truth(frames, tables):
    truth = tables["_truth"].set_index("patientunitstayid")
    for df in frames.values():
        assert (truth.loc[df.visit_detail_id, "died"].values == df.label.astype(bool).values).all()
        assert df.person_id.is_unique  # first stay only => one row per patient


def test_clean_network_passes_gate(network):
    vocab = Vocabulary()
    ref = sum(dq.reference_contribution(duckdb.connect(i.db_path, read_only=True)) for i in network)
    for i in network:
        con = duckdb.connect(i.db_path, read_only=True)
        assert dq.gate(dq.local_checks(con, vocab) + dq.reference_checks(con, ref))["passed"]


@pytest.mark.parametrize("fault,check", [("temp_fahrenheit", "value_plausibility_worst_measure"),
                                         ("creat_unit_mislabel", "value_plausibility_worst_measure"),
                                         ("local_lab_names", "mapping_coverage_codes"),
                                         ("label_drift", "ward_death_share_vs_network")])
def test_faults_fail_the_gate(tables, tmp_path, fault, check):
    infos = build_network(synth.inject_fault(tables, 1, fault), tmp_path, fhir_regions=())
    vocab = Vocabulary()
    ref = sum(dq.reference_contribution(duckdb.connect(i.db_path, read_only=True)) for i in infos)
    con = duckdb.connect(infos[0].db_path, read_only=True)
    result = dq.gate(dq.local_checks(con, vocab) + dq.reference_checks(con, ref))
    failed = {c["name"] for c in result["checks"] if not c["passed"]}
    assert not result["passed"] and check in failed


def test_network_reference_is_secure_aggregated_and_exact(network):
    contrib = {str(i.hospital_id): dq.reference_contribution(duckdb.connect(i.db_path, read_only=True))
               for i in network}
    regions = {str(i.hospital_id): str(i.region) for i in network}
    assert (dq.network_reference(contrib, regions, min_k=3) == sum(contrib.values())).all()


def test_small_counts_leave_only_as_pass_fail():
    checks = [dq._check("death_before_admission", "plausibility", 3, 0, higher_is_better=False, is_count=True),
              dq._check("label_leakage_deaths_in_window", "plausibility", 0, 0, higher_is_better=False, is_count=True),
              dq._check("mapping_coverage_codes", "conformance", 0.97, 0.95)]
    shared = {c["name"]: c for c in dq.gate(checks)["checks"]}
    assert shared["death_before_admission"]["value"] is None and not shared["death_before_admission"]["passed"]
    assert shared["label_leakage_deaths_in_window"]["value"] == 0
    assert shared["mapping_coverage_codes"]["value"] == 0.97
    local = {c["name"]: c for c in dq.gate(checks, local=True)["checks"]}
    assert local["death_before_admission"]["value"] == 3
