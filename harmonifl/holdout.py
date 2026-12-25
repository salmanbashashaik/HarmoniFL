"""Leave one synthetic hospital out. No external registry, model export or real data."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

from . import cohort, fl, synth, transfer_calibration
from .ledger import Ledger
from .metrics import summarize
from .network import build_network
from .vocab import Vocabulary


def _score(target: fl.Node, result: fl.RunResult) -> dict:
    # All eligible patients at the unseen hospital are test patients. Never use
    # its cached X, which may have been standardised for an earlier fold.
    labels, predictions = [], []
    for split in ("train", "val", "test"):
        x = target.transform(split, *result.norm)
        labels.append(target.y[split])
        predictions.append(fl.predict(result.cfg.model, result.weights, x))
    return summarize(np.concatenate(labels), np.concatenate(predictions))


def _surrogate(site: fl.Node, seed: int) -> fl.Node:
    """Class-conditional diagonal Gaussian baseline in transformed feature space."""
    node = copy.copy(site)
    node.X, node.steps = {}, 0
    rng = np.random.default_rng(fl._seed("surrogate", seed, site.id))
    x, y = site.raw["train"], site.y["train"]
    generated = np.full_like(x, np.nan)
    labels = rng.choice(y, size=len(y))
    for label in np.unique(y):
        group = x[y == label]
        for j in range(x.shape[1]):
            col = group[:, j]
            observed = col[np.isfinite(col)]
            if len(observed) < 2:
                continue
            mask = (labels == label) & (rng.random(len(labels)) < len(observed) / len(col))
            generated[mask, j] = rng.normal(observed.mean(), observed.std(), mask.sum())
    # The pooled trainer receives generated features only, even for its
    # unused validation/test partitions. Model selection stays disabled.
    node.raw = dict.fromkeys(("train", "val", "test"), generated)
    node.y = dict.fromkeys(node.raw, labels)
    return node


def evaluate_folds(nodes: list[fl.Node], seeds: int, rounds: int, extended=False, *, local_calibration=False) -> list[dict]:
    """Paired comparisons on a fixed synthetic network with disjoint patients."""
    if len(nodes) < 3 or len({n.id for n in nodes}) != len(nodes):
        raise ValueError("Need at least three distinct hospitals")
    if seeds < 1 or rounds < 1 or any(not n.n() or not n.n("val") for n in nodes):
        raise ValueError("Need positive seeds and rounds and nonempty train/validation splits")
    ordered = sorted(nodes, key=lambda n: n.info.hospital_id)
    rows = []
    for target in ordered:
        sources = [n for n in ordered if n.id != target.id]
        for seed in range(seeds):
            arms = [("fedavg", "flat", sources), ("forward", "sequential", sources),
                    ("reverse", "sequential", sources[::-1])]
            if extended:
                rng = np.random.default_rng(fl._seed("order", seed, target.id))
                arms.extend([("shuffled", "sequential", [sources[i] for i in rng.permutation(len(sources))]),
                             ("pooled", "central", sources),
                             ("surrogate", "central", [_surrogate(n, seed) for n in sources])])
            for arm, mode, sites in arms:
                cfg = fl.FLConfig(mode=mode, rounds=rounds, seed=seed, select_best=False,
                                  track_retention=extended and mode == "sequential")
                result = fl.run(sites, cfg)
                row = {"held_out": target.id, "seed": seed, "arm": arm,
                       "sources": [n.id for n in sites], "metrics": _score(target, result)}
                if local_calibration:
                    row["target_calibration"] = transfer_calibration.score_target(target, result)
                if cfg.track_retention:
                    row["loss_change"] = result.history[-1]["loss_change"]
                rows.append(row)
    return rows


def _summary(rows: list[dict]) -> dict:
    """Give hospitals equal weight. Single-class sites have no AUROC."""
    summary = {}
    for arm in sorted({r["arm"] for r in rows}):
        scores = [r["metrics"] for r in rows if r["arm"] == arm]
        valid = [s for s in scores if "auroc" in s]
        summary[arm] = {"folds": len(scores), "scored_folds": len(valid),
                        "mean_auroc": mean(s["auroc"] for s in valid) if valid else None,
                        "mean_brier": mean(s["brier"] for s in valid) if valid else None}
        changes = [v for r in rows if r["arm"] == arm and "loss_change" in r
                   for k, v in r["loss_change"].items() if k != r["sources"][-1]]
        if changes:
            summary[arm]["mean_loss_change"] = mean(changes)
    return summary


def run_holdout(out: Path, seeds: int = 3, rounds: int = 5, extended=False, networks=1,
                *, local_calibration=False, network_start=3) -> dict:
    """Generate a fresh network, even if the output directory contains another run."""
    if networks < 1 or network_start < 0:
        raise ValueError("Need a positive number of networks and a nonnegative start seed")
    vocab = Vocabulary()
    rows, configs = [], []
    for network_seed in range(network_start, network_start + networks):
        config = synth.SynthConfig(seed=network_seed, regions={"Midwest": 2, "South": 2, "West": 1},
                                   n_unknown_region=0, stays_per_hospital=(250, 450), cross_hospital_rate=0)
        configs.append(asdict(config))
        nodes = []
        with TemporaryDirectory() as tmp:
            for info in build_network(synth.generate(config), tmp, vocab=vocab):
                with duckdb.connect(info.db_path, read_only=True) as con:
                    nodes.append(fl.Node(info, cohort.build(con, vocab)))
        for row in evaluate_folds(nodes, seeds, rounds, extended, local_calibration=local_calibration):
            rows.append({**row, "network_seed": network_seed})
    result = {"source": "synthetic", "networks": configs, "seeds": seeds, "rounds": rounds,
              "summary": _summary(rows), "rows": rows}
    if local_calibration:
        result["target_calibration"] = transfer_calibration.summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "holdout.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    Ledger(out / "holdout_ledger.jsonl").append("synthetic_evaluation", artifact_id="holdout.json",
                                               seeds=seeds, rounds=rounds, networks=networks,
                                               network_start=network_start, extended=extended,
                                               model_exported=False, local_calibration=local_calibration)
    return result
