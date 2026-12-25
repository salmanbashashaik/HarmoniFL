"""Private local comparison. Run python scripts/seed_review.py RUN [RUN ...].

Compare only reviewed, approved aggregates outside the private environment.
Matching seeds alone cannot establish identical cohorts or explain differences.
"""
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys


def summarize(rows):
    groups = {}
    for row in rows:
        arm, seed = row["experiment"], row["seed"]
        group = groups.setdefault(arm, {})
        score = row.get("auroc")
        if type(seed) is not int or seed in group or score is None or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid seed, duplicate or undefined AUROC")
        group[seed] = score
    if not groups or any(set(g) != set(range(5)) for g in groups.values()):
        raise ValueError("Require exactly seeds 0 through 4 for each arm")
    return {k: {"mean": mean(v.values()), "sample_sd": stdev(v.values())} for k, v in sorted(groups.items())}


def compare(runs):
    reference = runs[0]
    if any(run.keys() != reference.keys() for run in runs):
        raise ValueError("Experiment sets differ")
    return {k: {"runs": [r[k] for r in runs],
                "mean_range": max(r[k]["mean"] for r in runs) - min(r[k]["mean"] for r in runs)}
            for k in reference}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    reports = [summarize(json.loads((Path(p) / "results.json").read_text())["rows"]) for p in sys.argv[1:]]
    print(json.dumps(compare(reports), indent=2))
