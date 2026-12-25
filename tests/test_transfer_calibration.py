import json

import numpy as np
import pytest

from harmonifl import cli, fl, holdout
from harmonifl import transfer_calibration as tc
from harmonifl.ledger import Ledger


def test_local_offset_only_uses_validation_and_never_mutates_weights(nodes, monkeypatch):
    target, *sources = nodes
    result = fl.run(sources, fl.FLConfig(mode="flat", rounds=1, select_best=False))
    original = result.weights.copy()
    observed = []
    fit = tc.calstudy.fit_site

    def check_fit(z, labels, slope):
        assert labels is target.y["val"] and not slope
        expected = fl._logits(result.cfg.model, original, target.transform("val", *result.norm))
        np.testing.assert_allclose(z, expected)
        observed.append(fit(z, labels, slope)[1])
        return 1., observed[-1]

    monkeypatch.setattr(tc.calstudy, "fit_site", check_fit)
    target.X.clear()
    first = tc.score_target(target, result)
    target.y["test"] = np.zeros_like(target.y["test"])
    second = tc.score_target(target, result)
    assert observed[0] == observed[1]
    assert second["auroc"] is None and "offset" not in first
    np.testing.assert_array_equal(original, result.weights)
    assert np.isfinite(second["local"]["log_loss"])


def test_order_gap_uses_pairs_instead_of_difference_of_means():
    def row(seed, arm, loss):
        metrics = dict(log_loss=loss, brier=.2)
        return dict(network_seed=3, held_out="h1", arm=arm, seed=seed,
                    target_calibration={"raw": metrics, "local": dict(metrics, log_loss=.4)})
    rows = [row(0, "forward", .3), row(0, "reverse", .5), row(1, "forward", .5), row(1, "reverse", .3)]
    report = tc.summarize(rows)
    assert report["mean_absolute_order_gap_log_loss"] == pytest.approx({"raw": .2, "local": 0.})
    assert report["arms"]["forward"]["improved_folds"] == 1
    for invalid in ([], rows[1:], rows + rows):
        with pytest.raises(ValueError):
            tc.summarize(invalid)


def test_calibration_option_runs_on_synthetic_folds(tmp_path, network, monkeypatch):
    monkeypatch.setattr(holdout.synth, "generate", lambda cfg: {})
    monkeypatch.setattr(holdout, "build_network", lambda tables, tmp, vocab: network[:3])
    cli.main(["holdout", "--out", str(tmp_path), "--network-start", "6", "--local-calibration", "--rounds", "1", "--seeds", "1"])
    result = json.loads((tmp_path / "holdout.json").read_text())
    assert result["target_calibration"]["paired_folds"] == 3
    scores = result["target_calibration"]
    assert scores["order_gap_by_network"] == {"6": scores["mean_absolute_order_gap_log_loss"]}
    assert result["networks"][0]["seed"] == 6
    assert len(result["rows"]) == 9
    with pytest.raises(SystemExit):
        cli.main(["holdout", "--network-start", "-1"])
    assert Ledger(tmp_path / "holdout_ledger.jsonl").entries()[0]["local_calibration"]
