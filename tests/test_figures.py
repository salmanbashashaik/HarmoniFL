import random
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from harmonifl import fl
from harmonifl.experiments import BASE, _row, aggregate, paired_differences, paired_table, summary_table
from harmonifl.figures import make_figures, reliability
from harmonifl.metrics import summarize


def _rows():
    rows = []
    for seed, bump in ((0, 0.0), (1, 0.02)):
        bins = [[0.05 * i + 0.025, 0.05 * i + 0.025 + bump, 50] for i in range(10)]
        rows.append({"experiment": "E5 hier+SecAgg", "seed": seed, "auroc": 0.74 + bump, "worst_hospital_auroc": 0.60,
                     "cal_slope": 1.0, "brier": 0.08, "epsilon_max": None, "lr": 0.1, "reliability": bins})
        for eps, a in ((1.0, 0.64), (3.0, 0.70), (8.0, 0.72)):
            rows.append({"experiment": f"E7 patient-level DP eps={eps:g}", "seed": seed, "auroc": a + bump,
                         "worst_hospital_auroc": a - 0.1, "cal_slope": 0.9, "brier": 0.09, "epsilon_max": eps,
                         "lr": 0.5, "reliability": bins})
    return rows


def test_aggregate_mean_and_sd():
    agg = {a["experiment"]: a for a in aggregate(_rows())}
    mean, sd = agg["E5 hier+SecAgg"]["auroc"]
    assert mean == pytest.approx(0.75) and sd == pytest.approx(0.01414, abs=1e-4)
    assert any("0.750 ± 0.014" in line for line in summary_table(_rows()))


def test_every_arm_reports_the_metrics_published_eicu_work_uses():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.1).astype(float)
    pooled = summarize(y, np.clip(0.08 + 0.2 * y + 0.1 * rng.standard_normal(400), 0.01, 0.99))
    row = {**_row("E5 hier+SecAgg", fl.RunResult(BASE, np.zeros(1), 0),
                  {"pooled": pooled, "worst_hospital_auroc": 0.61, "reliability": []}), "seed": 0, "lr": 0.1}
    metrics = {"auroc": pooled["auroc"], "auprc": pooled["auprc"], "brier": pooled["brier"],
               "cal_slope": pooled["cal_slope"], "cal_in_the_large": pooled["cal_in_the_large"],
               "ece": pooled["ece"], "worst_hospital_auroc": 0.61}
    assert {key: row.get(key) for key in metrics} == metrics and row["n_test"] == 400
    header, _, line = summary_table([row])
    cells = dict(zip((c.strip() for c in header.strip("|").split("|")), (c.strip() for c in line.strip("|").split("|"))))
    for column, key, nd in (("AUROC", "auroc", 3), ("AUPRC", "auprc", 3), ("worst-hospital AUROC", "worst_hospital_auroc", 3),
                            ("cal. slope", "cal_slope", 2), ("cal. in the large", "cal_in_the_large", 2),
                            ("Brier", "brier", 3), ("ECE", "ece", 3)):
        assert cells[column] == f"{metrics[key]:.{nd}f}"


def _paired_rows():
    rows = []
    for seed, e2 in ((0, 0.70), (1, 0.75), (2, 0.80)):
        def row(name, auroc, n_test=300):
            return {"experiment": name, "seed": seed, "auroc": auroc, "brier": 0.08, "ece": 0.02 + 0.01 * seed,
                    "n_test": n_test}
        rows += [row("E2 centralized", e2), row("E1 local-only", e2 - 0.1),
                 row("E3 flat FedAvg", e2 + 0.01),  # spreads 0.05 over seeds, like E2; the difference doesn't
                 row("E7 patient-level DP eps=3", e2 - 0.02 - 0.01 * seed),
                 row("E6 record-level DP eps=3 (all stays)", e2 + 0.03, n_test=520),  # all stays: other patients
                 row("E9 thin regions keep (min_k=4)", e2, n_test=280),  # a policy left a hospital out
                 row("E12 DP synthetic data, pooled eps=3", e2 + 0.02)]
        if seed < 2:
            rows.append(row("E4 hierarchical", e2 - 0.01))
    return rows


def test_paired_differences_pair_each_federated_arm_with_central_seed_by_seed():
    rows = _paired_rows()
    random.Random(0).shuffle(rows)  # pairs go by seed, not by position
    diffs = {d["experiment"]: d for d in paired_differences(rows)}
    assert set(diffs) == {"E3 flat FedAvg", "E4 hierarchical", "E7 patient-level DP eps=3"}
    assert [diffs[a]["seeds"] for a in ("E3 flat FedAvg", "E4 hierarchical", "E7 patient-level DP eps=3")] == [3, 2, 3]
    assert {a["experiment"]: a for a in aggregate(rows)}["E3 flat FedAvg"]["auroc"][1] == pytest.approx(0.05)
    mean, sd = diffs["E3 flat FedAvg"]["auroc"]
    assert mean == pytest.approx(0.01) and sd == pytest.approx(0.0, abs=1e-12)
    mean, sd = diffs["E7 patient-level DP eps=3"]["auroc"]
    assert mean == pytest.approx(-0.03) and sd == pytest.approx(0.01)
    assert diffs["E4 hierarchical"]["auroc"][0] == pytest.approx(-0.01)
    assert diffs["E3 flat FedAvg"]["ece"] == (0.0, 0.0) and diffs["E3 flat FedAvg"]["auprc"] == (None, None)
    table = "\n".join(paired_table(rows))
    assert "| E3 flat FedAvg | 3 | +0.010 ± 0.000 |  |  |  |  | +0.000 ± 0.000 | +0.000 ± 0.000 |" in table
    assert "| E7 patient-level DP eps=3 | 3 | -0.030 ± 0.010 |" in table
    assert paired_table([r for r in rows if r["experiment"] != "E2 centralized"]) == []


def test_figures_are_valid_svg(tmp_path):
    make_figures({"rows": _rows(), "source": "synthetic"}, tmp_path)
    for name in ("privacy_utility.svg", "arms.svg", "reliability.svg"):
        root = ET.parse(tmp_path / name).getroot()
        assert root.tag.endswith("svg")
        assert any(el.tag.endswith("title") for el in root.iter())  # hover values on marks


def test_reliability_figure_has_one_panel_per_arm_with_mean_over_seeds(tmp_path):
    make_figures({"rows": _rows(), "source": "synthetic"}, tmp_path)
    svg = "{http://www.w3.org/2000/svg}"
    panels = ET.parse(tmp_path / "reliability.svg").getroot().findall(f"{svg}g")
    assert [p.find(f"{svg}text").text for p in panels] == ["+ SecAgg", "+ DP ε=8", "+ DP ε=3", "+ DP ε=1"]
    tips = [c.find(f"{svg}title").text for c in panels[0].iter(f"{svg}circle")]
    assert len(tips) == 10  # one point per decile
    assert tips[0] == "+ SecAgg, risk bin 1 of 10: predicted 0.025, observed 0.035 ± 0.014"  # seeds 0.025, 0.045
    old = [{k: v for k, v in r.items() if k != "reliability"} for r in _rows()]  # an older results.json, without bins
    assert "no reliability data" in reliability(old, 2)
