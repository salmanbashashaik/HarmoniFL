"""Local-only gate review. Run python scripts/gate_review.py RUN.

Record release version, failing check, numerator/denominator, candidate
threshold, expected failure mode, and decision rationale privately. Freeze
the rule before evaluating held-out sites. Never tune on test AUROC.
"""
from collections import Counter
import json
from pathlib import Path
import sys


def describe(gates):
    failed = [g for g in gates.values() if not g["passed"]]
    reasons = Counter(name for g in failed for name in
                      {c["name"] for c in g["checks"] if c["critical"] and not c["passed"]})
    return {"sites": len(gates), "excluded": len(failed), "reasons": dict(reasons)}


def sweep(samples, thresholds, *, higher_is_better):
    """Local (rate, known_fault) pairs, e.g. injected faults against matched clean fixtures."""
    if {flag for _, flag in samples} != {False, True}:
        raise ValueError("Include clean and faulty reference sites")
    if any(value is None or not 0 <= value <= 1 for value, _ in samples):
        raise ValueError("Use unsuppressed local rates only")
    result = []
    for t in thresholds:
        if not 0 <= t <= 1:
            raise ValueError("Expected a rate threshold")
        decisions = [(v < t if higher_is_better else v > t, f) for v, f in samples]
        result.append({"threshold": t, "clean_excluded": sum(d and not f for d, f in decisions),
                       "faults_missed": sum(not d and f for d, f in decisions)})
    return result


if __name__ == "__main__":
    data = json.loads((Path(sys.argv[1]) / "results.json").read_text())
    print(json.dumps(describe(data["dq"]), indent=2))
