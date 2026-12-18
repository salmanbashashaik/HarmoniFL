"""Federated analytics before any training: DP feasibility counts with small-cell suppression.

Each node answers the cohort-count question with Laplace noise (sensitivity 1 for a
patient-level count) and suppresses small cells. Every answer debits the ledger. Note: numpy's
Laplace sampler is not hardened against floating-point side channels (Mironov 2012); a
production system would use a vetted DP library.
"""
from __future__ import annotations

import duckdb
import numpy as np

from .cohort import CohortSpec, cohort_sql
from .ledger import Ledger
from .policy import CountBudget, Policy, PolicyRefusal


def dp_count(true_count: int, epsilon: float, rng: np.random.Generator, suppress_below: int = 11):
    noisy = int(round(true_count + rng.laplace(0.0, 1.0 / epsilon)))
    return None if noisy < suppress_below else noisy


def feasibility(nodes: dict[str, str], spec: CohortSpec, epsilon: float, ledger: Ledger,
                seed: int = 0, suppress_below: int = 11, policies: dict[str, Policy] | None = None,
                budgets: dict[str, CountBudget] | None = None) -> dict:
    """nodes: node id -> OMOP db path. Returns released per-node counts and the network total.

    With `policies`, each hospital applies its own smallest releasable count and charges the
    query to its count budget (`budgets`, created if not given); a refusal is reported, not hidden.
    """
    rng = np.random.default_rng(seed)
    released, refusals = {}, []
    if policies is not None and budgets is None:
        budgets = {n: CountBudget.from_ledger(policies[n], ledger, n) for n in nodes}
    for node_id, db in nodes.items():
        floor = suppress_below
        if policies is not None:
            try:
                budgets[node_id].spend(epsilon)
            except PolicyRefusal as r:
                refusals.append(r.to_dict())
                ledger.append("refusal", **r.to_dict(), request="cohort_size count",
                              policy_hash=policies[node_id].digest)
                continue
            floor = policies[node_id].min_cell
        con = duckdb.connect(db, read_only=True)
        true = con.execute(f"SELECT count(DISTINCT person_id) FROM ({cohort_sql(spec)})").fetchone()[0]
        con.close()
        released[node_id] = dp_count(true, epsilon, rng, floor)
        ledger.append("dp_count", node=node_id, query="cohort_size", spec=spec.to_dict(), epsilon=epsilon,
                      mechanism="Laplace", sensitivity=1, suppressed=released[node_id] is None,
                      **({"policy_hash": policies[node_id].digest} if policies is not None else {}))
    total = sum(v for v in released.values() if v is not None)
    return {"per_node": released, "network_total_lower_bound": total,
            "suppressed_nodes": sum(v is None for v in released.values()), "refusals": refusals}
