"""Federated analytics before any training: DP feasibility counts with small-cell suppression.

Each node answers the cohort-count question with discrete Laplace noise (sensitivity 1 for a
patient-level count), drawn from fresh operating-system randomness so that it can't be
predicted and subtracted, and suppresses small cells. Every answer debits the ledger. The
sampler is exact (Canonne, Kamath & Steinke 2020) and uses integer arithmetic only, so the
floating-point attacks on textbook Laplace samplers (Mironov 2012) don't apply.
"""
from __future__ import annotations

import secrets
from fractions import Fraction
from random import Random

import duckdb

from .cohort import CohortSpec, cohort_sql
from .ledger import Ledger
from .policy import CountBudget, Policy, PolicyRefusal


def _bernoulli_exp(x: Fraction, rng: Random) -> bool:
    """True with probability exp(-x), exactly, for rational 0 <= x <= 1 (CKS 2020, Algorithm 1)."""
    k = 1
    while rng.randrange(x.denominator * k) < x.numerator:  # Bernoulli(x / k)
        k += 1
    return k % 2 == 1


def discrete_laplace(epsilon: float, rng: Random) -> int:
    """Integer noise y with P(y) proportional to exp(-epsilon * |y|): epsilon-DP for a count of sensitivity 1.

    Exact sampler of Canonne, Kamath & Steinke (2020, Algorithm 2) on the exact rational value of
    `epsilon`; `rng` only supplies uniform integers (`secrets.SystemRandom()` outside tests).
    """
    s, t = Fraction(epsilon).as_integer_ratio()
    while True:
        u = rng.randrange(t)
        if not _bernoulli_exp(Fraction(u, t), rng):
            continue
        v = 0
        while _bernoulli_exp(Fraction(1), rng):
            v += 1
        y = (u + t * v) // s  # P(y) proportional to exp(-epsilon * y) for y = 0, 1, 2, ...
        negative = rng.randrange(2) == 1
        if negative and y == 0:
            continue  # else 0 would come up twice as often as it should
        return -y if negative else y


def dp_count(true_count: int, epsilon: float, rng: Random, suppress_below: int = 11):
    noisy = true_count + discrete_laplace(epsilon, rng)
    return None if noisy < suppress_below else noisy


def feasibility(nodes: dict[str, str], spec: CohortSpec, epsilon: float, ledger: Ledger,
                suppress_below: int = 11, policies: dict[str, Policy] | None = None,
                budgets: dict[str, CountBudget] | None = None) -> dict:
    """nodes: node id -> OMOP db path. Returns released per-node counts and the network total.

    With `policies`, each hospital applies its own smallest releasable count and charges the
    query to its count budget (`budgets`, created if not given); a refusal is reported, not hidden.
    """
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
        released[node_id] = dp_count(true, epsilon, secrets.SystemRandom(), floor)
        ledger.append("dp_count", node=node_id, query="cohort_size", spec=spec.to_dict(), epsilon=epsilon,
                      mechanism="discrete Laplace", sensitivity=1, suppressed=released[node_id] is None,
                      **({"policy_hash": policies[node_id].digest} if policies is not None else {}))
    total = sum(v for v in released.values() if v is not None)
    return {"per_node": released, "network_total_lower_bound": total,
            "suppressed_nodes": sum(v is None for v in released.values()), "refusals": refusals}
