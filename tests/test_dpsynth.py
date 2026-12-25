import math

import numpy as np
import pytest
from scipy.stats import norm

from harmonifl import dpsynth, experiments
from harmonifl.cohort import FEATURES
from harmonifl.ledger import Ledger


def _achieved_delta(eps, s):
    return norm.cdf(1 / (2 * s) - eps * s) - math.exp(eps) * norm.cdf(-1 / (2 * s) - eps * s)


@pytest.mark.parametrize("eps", [0.5, 1.0, 3.0, 8.0])
def test_analytic_gaussian_calibration_is_tight(eps):
    s = dpsynth.analytic_gaussian_sigma(eps, 1e-5)
    assert _achieved_delta(eps, s) <= 1e-5 < _achieved_delta(eps, s * 0.99)
    if eps < 1:  # never noisier than the classic bound where that bound is valid
        assert s <= math.sqrt(2 * math.log(1.25 / 1e-5)) / eps


def test_release_shape_determinism_and_post_processing():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 74))
    y = (X[:, 0] + rng.normal(size=400) > 1.2).astype(int)
    a = dpsynth.release(X, y, 3.0, 1e-5, np.random.default_rng(1))
    b = dpsynth.release(X, y, 3.0, 1e-5, np.random.default_rng(1))
    np.testing.assert_array_equal(a.X, b.X)
    assert a.X.shape[1] == 74 and len(a.X) == len(a.y) and set(np.unique(a.X)) <= set(dpsynth.CENTRES)
    assert a.sensitivity == pytest.approx(math.sqrt(75)) and a.upload_bytes == a.X.nbytes + len(a.y)
    assert abs(len(a.y) - 400) < 6 * a.noise_multiplier * a.sensitivity  # noisy total, not the exact one


def test_one_patient_changes_counts_by_the_stated_sensitivity():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 74))
    y = rng.integers(0, 2, 50)

    def counts(X, y):
        c = np.zeros((2, 74, dpsynth.N_BINS))
        np.add.at(c, (y[:, None], np.arange(74)[None, :], np.digitize(X, dpsynth.EDGES)), 1.0)
        return np.concatenate([np.bincount(y, minlength=2), c.ravel()])

    diff = counts(X, y) - counts(X[1:], y[1:])
    assert np.linalg.norm(diff) == pytest.approx(math.sqrt(75))


@pytest.mark.parametrize("tree", [False, True])
def test_signal_survives_a_large_epsilon(tree):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(3000, 74))
    y = (X[:, 0] > 1.0).astype(int)
    rel = (dpsynth.release_tree(X, y, dpsynth.public_tree(FEATURES), 50.0, 1e-5, np.random.default_rng(4)) if tree
           else dpsynth.release(X, y, 50.0, 1e-5, np.random.default_rng(4)))
    w_hi = dpsynth.fit_pooled([rel])
    assert w_hi[0] > 0.5 and abs(w_hi[0]) > 5 * np.abs(w_hi[1:74]).mean()


def test_public_tree_comes_from_feature_names_and_hangs_summaries_off_their_mean():
    parents = dpsynth.public_tree(FEATURES)
    assert len(parents) == 74 and (parents == dpsynth.LABEL).sum() == 2 + 18   # age, sex, 18 means
    for j, p in enumerate(parents):
        if p != dpsynth.LABEL:  # min, max, missing flag -> the same measurement's mean -> the outcome
            assert FEATURES[p] == FEATURES[j].rpartition("_")[0] + "_mean" and parents[p] == dpsynth.LABEL
    X, y = np.zeros((4, 2)), np.array([0, 1, 0, 1])
    with pytest.raises(ValueError):  # a cycle is not a tree
        dpsynth.release_tree(X, y, np.array([1, 0]), 3.0, 1e-5, np.random.default_rng(0))


def test_tree_counts_move_by_the_stated_sensitivity_for_every_patient():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(60, 74))
    y = rng.integers(0, 2, 60)
    parents = dpsynth.public_tree(FEATURES)

    def measured(X, y):
        class_n, tables = dpsynth.tree_counts(X, y, parents)
        return np.concatenate([class_n, tables.ravel()])

    full = measured(X, y)
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        diff = full - measured(X[keep], y[keep])
        assert np.linalg.norm(diff) == pytest.approx(math.sqrt(75)) and set(np.unique(diff)) == {0.0, 1.0}
    rel = dpsynth.release_tree(X, y, parents, 3.0, 1e-5, np.random.default_rng(1))
    flat = dpsynth.release(X, y, 3.0, 1e-5, np.random.default_rng(1))
    assert rel.sensitivity == pytest.approx(math.sqrt(75))  # the noise is calibrated to what one patient moves
    assert (rel.sensitivity, rel.noise_multiplier) == (flat.sensitivity, flat.noise_multiplier)  # same noise


def test_tree_release_shape_and_determinism():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 74))
    y = (X[:, 0] + rng.normal(size=400) > 1.2).astype(int)
    a, b = (dpsynth.release_tree(X, y, dpsynth.public_tree(FEATURES), 3.0, 1e-5, np.random.default_rng(1))
            for _ in range(2))
    np.testing.assert_array_equal(a.X, b.X)
    assert a.X.shape[1] == 74 and len(a.X) == len(a.y) and set(np.unique(a.X)) <= set(dpsynth.CENTRES)
    assert a.upload_bytes == a.X.nbytes + len(a.y)
    assert abs(len(a.y) - 400) < 6 * a.noise_multiplier * a.sensitivity  # noisy total, not the exact one


def test_tree_generator_keeps_a_correlation_the_marginal_generator_drops():
    rng = np.random.default_rng(6)
    x0 = rng.normal(size=4000)
    X = np.column_stack([x0, x0 + 0.2 * rng.normal(size=4000)])  # e.g. the mean and min of one measurement
    y = rng.integers(0, 2, 4000)
    tree = dpsynth.release_tree(X, y, np.array([dpsynth.LABEL, 0]), 8.0, 1e-5, np.random.default_rng(7))
    flat = dpsynth.release(X, y, 8.0, 1e-5, np.random.default_rng(7))
    real = np.corrcoef(dpsynth.binned(X).T)[0, 1]
    assert real > 0.9 and np.corrcoef(tree.X.T)[0, 1] > real - 0.05 and abs(np.corrcoef(flat.X.T)[0, 1]) < 0.1


def test_e12_runs_and_logs_one_release_per_hospital(network, frames, tmp_path):
    ledger = Ledger(tmp_path / "l.jsonl")
    rows = experiments.run_e12(network, frames, ledger, epsilons=(3.0,), seeds=(0,))
    assert len(rows) == 6 and [r["epsilon_max"] for r in rows[4:]] == [3.0, 3.0]
    assert all(0 <= r["auroc"] <= 1 for r in rows)
    rel = [e for e in ledger.entries() if e["kind"] == "synthetic_release"]
    assert len(rel) == 2 * len(network) and all(e["epsilon"] == 3.0 for e in rel)
    for mechanism in {e["mechanism"] for e in rel}:  # one release per hospital per synthesizer
        assert sorted(e["hospital"] for e in rel if e["mechanism"] == mechanism) == sorted(
            f"h{i.hospital_id:03d}" for i in network)
    assert len({e["mechanism"] for e in rel}) == 2
    assert "synthetic-data release" in ledger.privacy_statement() and ledger.verify()


def test_e12_reference_arm_uses_the_same_trainer_without_privacy(network, frames, tmp_path):
    rows = experiments.run_e12(network, frames, Ledger(tmp_path / "l.jsonl"), epsilons=(8.0,), seeds=(0,))
    ref, ref_binned, ref_gen, ref_tree, syn, syn_tree = rows
    assert "no noise" in ref_gen["experiment"] and ref_gen["epsilon_max"] is None
    assert ref["experiment"].startswith("E12 reference") and ref["epsilon_max"] is None
    assert "binned" in ref_binned["experiment"] and ref_binned["epsilon_max"] is None
    assert "tree generator, no noise" in ref_tree["experiment"] and ref_tree["epsilon_max"] is None
    assert syn["epsilon_max"] == 8.0 and syn_tree["epsilon_max"] == 8.0 and "tree" in syn_tree["experiment"]
