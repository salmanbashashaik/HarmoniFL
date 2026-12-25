import json

from harmonifl import experiments, share
from harmonifl.ledger import Ledger


def test_shareable_summary_has_no_per_hospital_counts(tmp_path):
    out = {"network": [{"region": "Midwest"}] * 12 + [{"region": "Northeast"}] * 3,
           "dq": {"1": {"passed": True, "checks": []}, "2": {"passed": False, "checks": [
               {"name": "value_plausibility_worst_measure", "passed": False, "critical": True}]}},
           "feasibility": {"per_node": {"h001": 236}, "network_total_lower_bound": 3598},
           "rows": [{"experiment": "E5", "seed": 0, "auroc": 0.8, "auprc": 0.3, "brier": 0.08, "cal_slope": 1.0,
                     "worst_hospital_auroc": 0.7, "epsilon_max": None}]}
    (tmp_path / "results.json").write_text(json.dumps(out))
    text = share.shareable_summary(tmp_path)
    assert "Northeast: 3" in text and "236" not in text and "3,600" in text
    assert (tmp_path / "shareable_summary.md").exists()


def test_shareable_summary_and_report_have_federated_minus_central(tmp_path):
    rows = [{"experiment": name, "seed": seed, "auroc": auroc + 0.01 * seed, "auprc": 0.3, "brier": 0.08,
             "cal_slope": 1.0, "cal_in_the_large": 0.0, "ece": 0.02, "worst_hospital_auroc": 0.6,
             "epsilon_max": None, "n_test": 300}
            for seed in (0, 1) for name, auroc in (("E2 centralized", 0.80), ("E3 flat FedAvg", 0.81))]
    out = {"network": [{"region": "Midwest"}] * 12, "dq": {}, "feasibility": {"network_total_lower_bound": 3598},
           "rows": rows}
    (tmp_path / "results.json").write_text(json.dumps(out))
    line = ("| E3 flat FedAvg | 2 | +0.010 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.00 ± 0.00 | +0.00 ± 0.00 | "
            "+0.000 ± 0.000 | +0.000 ± 0.000 |")
    shared = line.replace("+0.000 ± 0.000 | ", "", 1)  # without the worst hospital's own value
    assert shared in share.shareable_summary(tmp_path).splitlines()
    assert line in experiments.report(out).splitlines()


def test_shareable_privacy_statement_has_no_single_hospital_values(tmp_path):
    led = Ledger(tmp_path / "ledger.jsonl")
    led.append("policy", hospital="h007", policy_hash="a" * 64)
    led.append("refusal", hospital="h007", request="counts", rule="min_cell", reason="too small")
    led.append("model_release", artifact_id="E7", epsilon_max=3.0, delta=1e-5, unit_of_privacy="patient",
               accountant="rdp", sigma_min=0.71, sigma_max=1.93, steps_max=417, max_grad_norm=1.0)
    private, shared = led.privacy_statement(), led.privacy_statement(shareable=True)
    for value in ("0.71", "1.93", "417", "h007"):
        assert value in private and value not in shared
    assert "(3.00, 1e-05)-DP" in shared and "clipping C=1.0" in shared
    (tmp_path / "privacy_statement.md").write_text(private)
    (tmp_path / "results.json").write_text(json.dumps({"network": [], "dq": {}, "rows": []}))
    text = share.shareable_summary(tmp_path)  # no feasibility total either: shown as n/a, not a crash
    assert "417" not in text and "rounded): n/a." in text


def test_shareable_summary_has_e13s_privacy_spend_and_no_worst_hospital(tmp_path):
    rows = [{"experiment": e, "seed": 0, "auroc": 0.8, "auprc": 0.3, "brier": 0.08, "cal_slope": 1.0,
             "cal_in_the_large": 0.0, "ece": 0.02, "worst_hospital_auroc": 0.6174 + d, "n_test": 9, "epsilon_max": None}
            for e, d in (("E2 centralized", 0.0), ("E5 hier", 0.0111))]
    (tmp_path / "results.json").write_text(json.dumps({"network": [], "dq": {}, "rows": rows}))
    Ledger(tmp_path / "calibration_ledger.jsonl").append(
        "model_release", artifact_id="E13 arm", epsilon_max=3.0, delta=1e-5, unit_of_privacy="patient",
        accountant="rdp", sigma_min=0.71, sigma_max=1.93, steps_max=417, max_grad_norm=5.0)
    text = share.shareable_summary(tmp_path)
    assert "E13 arm" in text and "at most the sum of their epsilons" in text and "417" not in text
    assert "worst" not in text.lower() and "0.617" not in text and "+0.011" not in text
    assert "0.617" in "\n".join(experiments.summary_table(rows))  # still in the private report
    table = [line for line in text.splitlines() if line.startswith("| E")]
    assert len({line.count("|") for line in table if line.startswith(("| Exp", "| E2", "| E5 hier | 1 | 0.8"))}) == 1
