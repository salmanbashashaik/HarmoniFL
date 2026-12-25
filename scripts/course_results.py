"""Regenerate the offline presentation's aggregate data from the three synthetic demos."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def build(study, faults, live):
    if study["source"] != "synthetic" or live["source"] != "synthetic" or not faults["faulty_sites"]:
        raise ValueError("Only the synthetic study, injected faults and process demonstration are supported")
    arms = ("forward", "reverse", "shuffled", "fedavg", "pooled", "surrogate")
    groups, pairs = defaultdict(list), defaultdict(dict)
    for row in study["rows"]:
        arm, net = row["arm"], int(row["network_seed"])
        score = row["metrics"]["auroc"]
        groups[net, arm].append(score)
        pairs[net, row["held_out"], row["seed"]][arm] = score
    gaps = [pair["forward"] - pair["reverse"] for pair in pairs.values()]
    by_network = {seed: [mean(groups[seed, arm]) for arm in arms]
                  for seed in sorted({k[0] for k in pairs})}
    impacts = [[r["auroc"] for r in faults["rows"] if r["experiment"] == name]
               for name in ["E8 reference", "E8 faulty", "E8 gated", "E8 DP only"]]
    return dict(
        pairs=len(gaps), wins=sum(g > 0 for g in gaps), gap=mean(map(abs, gaps)), networks=by_network,
        runs=len(study["rows"]), seeds=int(study["seeds"]), rounds=int(study["rounds"]),
        auroc=[study["summary"][a]["mean_auroc"] for a in arms],
        brier=[study["summary"][a]["mean_brier"] for a in arms],
        retention=[study["summary"][a]["mean_loss_change"] for a in arms[:3]],
        faults=list(map(mean, impacts)), fault_seeds=len(impacts[0]),
        caught=len(set(map(int, faults["faulty_sites"])) & set(faults["gate_failed"])),
        live=[live["results"][a]["auroc"] for a in ["equal_site_average", "forward", "reverse"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("docs/course/results.js"))
    args = parser.parse_args()
    results = build(*(json.loads((args.runs / name).read_text())
                      for name in ["study/holdout.json", "faults/e8.json", "live/federation.json"]))
    args.out.write_text("const results = " + json.dumps(results, allow_nan=False, indent=2) + ";\n")
