"""Secondary paired analysis for the synthetic hospital-order experiment.

No target rows are used by the base model. Only the local validation split
is used to fit a constant offset. Both predictions face the same test rows.
"""
from collections import defaultdict
from statistics import mean

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from . import calstudy, fl


def score_target(target: fl.Node, result: fl.RunResult) -> dict:
    """Return scores only. Keep the local offset and per-patient predictions private."""
    if not target.n("val") or not target.n("test"):
        raise ValueError("Target calibration requires nonempty validation and test splits")

    def logits(part):
        # target.X can still contain scaling from a previous source fold.
        x = target.transform(part, *result.norm)
        return fl._logits(result.cfg.model, result.weights, x)

    _, offset = calstudy.fit_site(logits("val"), target.y["val"], slope=False)
    z = logits("test")
    y = target.y["test"]

    def metrics(m):
        return {"log_loss": calstudy.log_loss(y, m),
                "brier": float(np.mean((expit(m) - y) ** 2))}

    # An intercept preserves ranking, so AUROC is identical before and after.
    return {"raw": metrics(z), "local": metrics(z + offset),
            "auroc": float(roc_auc_score(y, z)) if len(np.unique(y)) == 2 else None}


def summarize(rows):
    """Aggregate paired folds, giving each hospital and training seed equal weight."""
    by_arm = defaultdict(list)
    pairs = defaultdict(dict)
    for row in rows:
        key = row["network_seed"], row["held_out"], row["seed"]
        arm = row["arm"]
        if arm in pairs[key]:
            raise ValueError("Duplicate arm for one target and seed")
        scores = row["target_calibration"]
        pairs[key][arm] = scores
        by_arm[arm].append(scores)
    if not pairs or not {"forward", "reverse"} <= by_arm.keys() or any(
            arms.keys() != by_arm.keys() for arms in pairs.values()):
        raise ValueError("Require complete paired forward and reverse folds")

    arms = {}
    for arm, scores in sorted(by_arm.items()):
        arms[arm] = {f"{mode}_{metric}": mean(s[mode][metric] for s in scores)
                     for mode in ("raw", "local") for metric in ("log_loss", "brier")}
        arms[arm]["improved_folds"] = sum(s["local"]["log_loss"] < s["raw"]["log_loss"] for s in scores)
    def gaps(folds):
        return {mode: mean(abs(pair["forward"][mode]["log_loss"] - pair["reverse"][mode]["log_loss"])
                           for pair in folds) for mode in ("raw", "local")}

    # Repeated seeds at a site are dependent. Also show each simulated network separately.
    networks = defaultdict(list)
    for (network, _, _), pair in pairs.items():
        networks[network].append(pair)
    return {"paired_folds": len(pairs), "arms": arms, "mean_absolute_order_gap_log_loss": gaps(pairs.values()),
            "order_gap_by_network": {str(k): gaps(v) for k, v in sorted(networks.items())}}
