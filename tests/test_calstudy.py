import json
from collections import defaultdict
from dataclasses import replace

import numpy as np
from sklearn.metrics import roc_auc_score

from harmonifl import calstudy, fl, share, synth
from harmonifl.metrics import calibration_in_the_large


def _patients(n, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(-2, 1.2, n)
    return z, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)


def test_site_fit_undoes_a_known_distortion_and_never_changes_the_order():
    z, y = _patients(20_000)
    distorted = 3 * z + 1.5  # too extreme and shifted: the inverse is a = 1/3, c = -0.5
    a, c = calstudy.fit_site(distorted, y, slope=True)
    assert abs(a - 1 / 3) < 0.03 and abs(c + 0.5) < 0.08
    assert abs(calstudy.log_loss(y, a * distorted + c) - calstudy.log_loss(y, z)) < 1e-3
    assert roc_auc_score(y, a * distorted + c) == roc_auc_score(y, distorted)


def test_a_tiny_hospital_stays_near_the_shared_model():
    z, _ = _patients(8)
    a, c = calstudy.fit_site(z, np.zeros(8), slope=True)  # no deaths: an unpenalised fit would run to -infinity
    assert abs(c) < 1.5 and 0 < a < 2


def test_analyse_pairs_hospitals_and_separates_repairable_from_not():
    arms = {calstudy.LOCAL: 0.0, calstudy.NO_DP: 0.0, "federated, eps=1": 0.1}
    rows = [{"arm": a, "mode": m, "seed": 0, "hospital": h, "auroc": 0.8 - cost,
             "log_loss": base + (cost if m in ("raw", "shared") else 0), "abs_citl": 0.1}
            for a, cost in arms.items() for m in calstudy.MODES
            for h, base in (("h1", 0.2), ("h2", 0.9), ("h3", 0.4), ("h4", 0.6))]  # MIN_HOSPITALS
    pooled = [{"arm": a, "mode": m, "slope": 1.0, "citl": 0.0} for a in arms for m in calstudy.MODES]
    cost = calstudy.analyse(rows, pooled, ["h1"])["costs"][0]
    assert np.allclose(cost["log_loss_cost raw"], 0.1) and np.allclose(cost["log_loss_cost site"], 0)
    assert np.allclose(cost["auroc_cost"], -0.1)


def _assert_no_figure_is_one_hospitals_value(out, rows):
    """No number E13 reports equals a single hospital's value: its seed average for an arm and recalibration,
    or the difference between two arms' (what the paired costs average)."""
    own = defaultdict(list)
    for r in rows:
        for k in ("log_loss", "auroc", "abs_citl"):
            if r[k] is not None:
                own[r["arm"], r["mode"], k, r["hospital"]].append(r[k])
    own = {key: np.mean(v) for key, v in own.items()}
    arms = {r["arm"] for r in rows}
    values = [*own.values(), *(v - own[b, m, k, h] for (a, m, k, h), v in own.items() for b in arms
                               if b != a and (b, m, k, h) in own)]
    figures = [v for r in out["table"] for v in r.values() if isinstance(v, float)]
    figures += [x for c in out["costs"] for v in c.values() if isinstance(v, list) for x in v]
    assert figures and not np.isclose(np.array(figures)[:, None], np.array(values)[None, :], rtol=0, atol=1e-9).any()


def test_no_reported_figure_is_one_hospitals_own_value():
    rng = np.random.default_rng(0)
    arms = (calstudy.LOCAL, calstudy.NO_DP, "federated, eps=1")
    pooled = [{"arm": a, "mode": m, "slope": 1.0, "citl": 0.0} for a in arms for m in calstudy.MODES]
    for n in range(1, 9):  # before the minimum, 2 or 3 hospitals put an interval's end on one hospital's value
        hospitals, small = [f"h{i:03d}" for i in range(n)], [f"h{i:03d}" for i in range(max(1, n // 2))]
        rows = [{"arm": a, "mode": m, "seed": s, "hospital": h, "log_loss": rng.random(), "auroc": rng.random(),
                 "abs_citl": rng.random()} for a in arms for m in calstudy.MODES for s in (0, 1) for h in hospitals]
        out = calstudy.analyse(rows, pooled, small)
        _assert_no_figure_is_one_hospitals_value(out, rows)
        enough, enough_small = n >= calstudy.MIN_HOSPITALS, len(small) >= calstudy.MIN_HOSPITALS
        assert all((r["log_loss"] is not None) == enough and (r["auroc_small"] is not None) == enough_small
                   for r in out["table"])
        assert all((c["log_loss_cost raw"] is not None) == (enough if c["group"] == "all" else enough_small)
                   for c in out["costs"])
        assert ("| n/a |" in calstudy.report(out)) == (not enough_small)


def test_study_runs_and_its_shareable_output_names_no_hospital(tmp_path):
    cfg = synth.SynthConfig(regions={"Midwest": 3, "South": 3}, n_unknown_region=0, stays_per_hospital=(150, 250))
    out = calstudy.run(tmp_path, cfg, seeds=(0,), epsilons=(3.0,))
    rows = json.loads((tmp_path / "calibration_hospitals_PRIVATE.json").read_text())
    auroc = defaultdict(set)  # within-hospital AUROC is the same however it is recalibrated
    for r in rows:
        auroc[r["arm"], r["seed"], r["hospital"]].add(None if r["auroc"] is None else round(r["auroc"], 6))
    assert all(len(v) == 1 for v in auroc.values()) and any(v != {None} for v in auroc.values())
    assert '"h0' not in (tmp_path / "calibration_study.json").read_text()
    assert "| h0" not in (tmp_path / "calibration_study.md").read_text()
    # The real-data run shares it through `harmonifl share`: no hospital id, no hospital's own value.
    (tmp_path / "results.json").write_text(json.dumps({"network": [], "dq": {}, "rows": [],
                                                      "feasibility": {"network_total_lower_bound": 3598}}))
    text = share.shareable_summary(tmp_path)
    assert calstudy.report(out) in text and not any(h in text for h in {r["hospital"] for r in rows})
    _assert_no_figure_is_one_hospitals_value(out, rows)


def test_clip_norm_check_runs_both_clipped_arms_at_each_norm():
    default = calstudy.make_arms()  # the real-data run's arms: names and clip norm unchanged
    assert list(default) == [calstudy.LOCAL, calstudy.NO_DP, calstudy.CLIP, *(f"federated, eps={e}" for e in (8, 3, 1))]
    assert {c.dp.max_grad_norm for c in default.values() if c.dp} == {1.0}
    norms = (0.5, 1.0, 2.0, 5.0)
    check = calstudy.make_arms((3.0,), norms)
    clipped = {name: c.dp for name, c in check.items() if c.dp}
    assert len(clipped) == 2 * len(norms) and {(d.max_grad_norm, d.noise_multiplier, d.epsilon) for d in
                                               clipped.values()} == {(c, s, 3.0) for c in norms for s in (0.0, None)}
    for name, d in clipped.items():  # `run` keeps out of the ledger exactly the arms named "clipping only"
        assert name.endswith(f", C={d.max_grad_norm:g}") and name.startswith(calstudy.CLIP) == (d.noise_multiplier == 0)
    assert all(check[a] == default[a] for a in (calstudy.LOCAL, calstudy.NO_DP))


def test_dp_sgd_clips_each_patient_at_the_arms_clip_norm(nodes):
    """The check's arms differ only in the clip norm, so it must reach DP-SGD's per-patient clipping: with the noise
    off and the same Poisson batches, the update scales with the norm when it clips every patient's gradient, and
    the norm changes nothing when it clips none."""
    node = nodes[0]
    f = node.raw["train"].shape[1]
    node.set_normalization(np.zeros(f), np.ones(f))
    node.sigma = 0.0
    clip = calstudy.make_arms(epsilons=())[calstudy.CLIP]

    def update(c):
        return fl.local_train(node, np.zeros(f + 1), replace(clip, dp=replace(clip.dp, max_grad_norm=c)), 0)

    every, twice = update(1e-8), update(2e-8)  # every patient's gradient has norm at least 0.5 here
    assert np.linalg.norm(twice - 2 * every) < 1e-4 * np.linalg.norm(twice)
    none = update(1e6)
    assert np.abs(none).max() > 0.01 and np.array_equal(update(2e6), none)


def test_calibration_in_the_large_converges_from_a_badly_calibrated_model():
    z, y = _patients(3_000)
    for shift in (-9.0, 9.0):  # plain Newton overshot from here and returned values in the millions
        assert abs(calibration_in_the_large(y, 1 / (1 + np.exp(-(z + shift)))) + shift) < 0.3
