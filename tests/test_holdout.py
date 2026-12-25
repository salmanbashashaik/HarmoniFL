import json

import numpy as np
import pytest

from harmonifl import cli, fl, holdout
from harmonifl.dp import DPConfig
from harmonifl.ledger import Ledger


def test_sequential_passes_weights_between_sites_and_cycles(nodes, monkeypatch):
    calls = []

    def train(node, w, cfg, round_seed):
        calls.append((node.id, w.copy(), round_seed))
        return w + 0.01

    monkeypatch.setattr(fl, "local_train", train)
    sites = nodes[:2]
    result = fl.run(sites, fl.FLConfig(mode="sequential", rounds=2, select_best=False))
    assert [site for site, _, _ in calls] == [n.id for n in sites] * 2
    for i, (_, w, _) in enumerate(calls):
        np.testing.assert_allclose(w, calls[0][1] + 0.01 * i)
    np.testing.assert_allclose(result.weights, calls[0][1] + 0.04)
    assert result.best_round == 2
    sequential_seeds = [c[2] for c in calls]
    calls.clear()
    fl.run(sites, fl.FLConfig(mode="flat", rounds=2, select_best=False))
    assert [c[2] for c in calls] == sequential_seeds


@pytest.mark.parametrize("kwargs", [{"secagg": "regional"}, {"dp": DPConfig(3)}, {"region_rounds": 2}])
def test_sequential_rejects_unsupported_options(nodes, kwargs):
    with pytest.raises(ValueError, match="Sequential"):
        fl.run(nodes, fl.FLConfig(mode="sequential", **kwargs))


def test_folds_exclude_target_and_use_only_source_statistics(nodes, monkeypatch):
    sites = nodes[:3]
    original = fl.run
    seen = []

    def checked_run(sources, cfg):
        target, = [n for n in sites if n not in sources]
        seen.append(target.id)
        result = original(sources, cfg)
        expected = np.nanmean(np.vstack([n.raw["train"] for n in sources]), axis=0)
        np.testing.assert_allclose(result.norm[0], np.nan_to_num(expected), atol=1e-8)
        assert not cfg.select_best
        return result

    monkeypatch.setattr(fl, "run", checked_run)
    rows = holdout.evaluate_folds(sites[::-1], seeds=1, rounds=1)
    assert len(rows) == 9
    assert seen == [row["held_out"] for row in rows]
    for target in sites:
        fold = [r for r in rows if r["held_out"] == target.id]
        assert [r["arm"] for r in fold] == ["fedavg", "forward", "reverse"]
        assert fold[0]["sources"] == fold[1]["sources"] == fold[2]["sources"][::-1]
        assert all(target.id not in r["sources"] for r in fold)
        assert all(r["metrics"]["n"] == sum(map(len, target.y.values())) for r in fold)


def test_single_class_fold_is_counted_but_not_scored():
    stats = holdout._summary([{"arm": "forward", "metrics": {"n": 4, "prevalence": 0}}])
    assert stats["forward"] == {"folds": 1, "scored_folds": 0, "mean_auroc": None, "mean_brier": None}


def test_holdout_cli_ignores_existing_network(tmp_path, network, monkeypatch):
    # Reuse the fixture to avoid generating a second full network in CI.
    monkeypatch.setattr(holdout.synth, "generate", lambda config: {})
    monkeypatch.setattr(holdout, "build_network", lambda tables, tmp, vocab: network[:3])
    (tmp_path / "network").mkdir()
    registry = tmp_path / "network" / "registry.json"
    registry.write_text("must not be read")
    cli.main(["holdout", "--seeds", "1", "--rounds", "1", "--out", str(tmp_path)])
    report = json.loads((tmp_path / "holdout.json").read_text())
    assert report["source"] == "synthetic" and len(report["rows"]) == 9
    assert registry.read_text() == "must not be read"
    ledger = Ledger(tmp_path / "holdout_ledger.jsonl")
    assert ledger.verify() and len(ledger.entries()) == 1
