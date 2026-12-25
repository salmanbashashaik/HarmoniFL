"""Federated stratified counts answered within each hospital's policy (query layer, v0).

A researcher asks for a count of the cohort broken down by some attributes (age band, sex,
outcome). Each hospital answers on its own data at the most detailed level *its* policy allows:
the age-band width is the wider of the requested width and the hospital's `min_age_band_years`.
Every cell gets discrete Laplace noise (each patient is in exactly one cell, so the whole table costs
`epsilon` by parallel composition) and cells below the hospital's `min_cell` are suppressed.
The answer states which level was used and why, and every answer is charged to the hospital's
count budget and written to the ledger.

This is deliberately the simple, data-independent version. Choosing the *least detailed*
answer that still answers the researcher's question (Topic 1) and consent-aware, formally
verified generalisation (Topic 2) are meant to build on this interface.
"""
from __future__ import annotations

import math
import secrets
from dataclasses import asdict, dataclass, field
from random import Random

import duckdb

from .analytics import discrete_laplace
from .cohort import CohortSpec, cohort_sql
from .ledger import Ledger
from .policy import CountBudget, Policy, PolicyRefusal
from .vocab import STANDARD

GROUPABLE = ("age_band", "sex", "died")


@dataclass
class CountQuery:
    group_by: tuple[str, ...] = ("age_band", "sex")
    age_band_years: int = 10
    epsilon: float = 0.1
    cohort: CohortSpec = field(default_factory=CohortSpec)

    def __post_init__(self):
        self.group_by = tuple(self.group_by)
        bad = set(self.group_by) - set(GROUPABLE)
        if bad:
            raise ValueError(f"cannot group by {sorted(bad)}; choose from {list(GROUPABLE)}")
        if len(set(self.group_by)) != len(self.group_by):
            raise ValueError("Duplicate group-by dimension")
        if type(self.age_band_years) is not int or not math.isfinite(self.epsilon):
            raise ValueError("Use a finite budget and integer age width")
        if not self.cohort.first_stay_only:
            raise ValueError("Patient counts require the first stay per person")
        if self.epsilon <= 0 or self.age_band_years < 1:
            raise ValueError("epsilon must be > 0 and age_band_years >= 1")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["group_by"] = list(self.group_by)
        return d


def _cells(con: duckdb.DuckDBPyConnection, q: CountQuery, width: int) -> dict[tuple, int]:
    cols = {"age_band": f"floor(c.age / {width}) * {width}",
            "sex": f"CASE WHEN c.gender_concept_id = {STANDARD['gender_male'][0]} THEN 'male' "
                   "ELSE 'female_or_unknown' END",
            "died": "c.died::INT"}
    sel = [f"{cols[g]} AS {g}" for g in q.group_by]
    by = ", ".join(str(i+1) for i in range(len(sel)))
    sql = (f"SELECT {', '.join(sel + ['count(DISTINCT c.person_id) AS n'])} "
           f"FROM ({cohort_sql(q.cohort)}) c")
    if by:
        sql += f" GROUP BY {by} ORDER BY {by}"
    rows = con.execute(sql).fetchall()
    return {tuple(r[:-1]): int(r[-1]) for r in rows}


def answer(con: duckdb.DuckDBPyConnection, q: CountQuery, policy: Policy, budget: CountBudget,
           rng: Random) -> dict:
    """One hospital's answer. Raises PolicyRefusal if the policy forbids it or the budget is spent."""
    if budget.policy != policy:
        raise ValueError("Budget does not match hospital policy")
    budget.spend(q.epsilon)  # checks participation, 'counts' output and the remaining budget
    width = max(q.age_band_years, policy.min_age_band_years) if "age_band" in q.group_by else None
    reason = None
    if width is not None:
        reason = ("as requested" if width == q.age_band_years
                  else f"widened from {q.age_band_years} to the hospital's minimum of {width} years")
    cells = []
    suppressed = 0
    for key, n in _cells(con, q, width or 1).items():
        noisy = n + discrete_laplace(q.epsilon, rng)
        label = dict(zip(q.group_by, key))
        if "age_band" in label:
            lo = int(label["age_band"])
            label["age_band"] = f"{lo}-{lo + width - 1}"
        if noisy < policy.min_cell:
            suppressed += 1
            continue
        cells.append({**label, "count": noisy})
    if not cells:
        reason = "no cells released under the suppression threshold"
    elif not q.group_by:
        reason = "a total answers the request"
    level = "suppressed" if not cells else ("total" if not q.group_by else "stratified")
    return {"hospital": policy.hospital_id, "age_band_years": width, "level_reason": reason or "as requested",
            "output_level": level,
            "cells": cells, "suppressed_cells": suppressed, "epsilon": q.epsilon, "min_cell": policy.min_cell}


def federated_counts(dbs: dict[str, str], q: CountQuery, policies: dict[str, Policy],
                     budgets: dict[str, CountBudget], ledger: Ledger) -> dict:
    """Ask every hospital; sum the released cells. Refusals and suppressions are reported, not hidden.

    Each hospital draws its noise from fresh operating-system randomness: with a seed anyone could
    know, the noise could be subtracted.

    Cells are added only where hospitals used the same age-band width; hospitals that had to
    answer more coarsely are reported separately rather than forced onto a finer grid.
    """
    answers, refusals = {}, []
    for hid, db in sorted(dbs.items()):
        con = duckdb.connect(db, read_only=True)
        try:
            answers[hid] = answer(con, q, policies[hid], budgets[hid], secrets.SystemRandom())
            ledger.append("dp_count", node=hid, query="stratified_count", spec=q.to_dict(), epsilon=q.epsilon,
                          mechanism="discrete Laplace", sensitivity=1, policy_hash=policies[hid].digest,
                          age_band_years=answers[hid]["age_band_years"],
                          suppressed=answers[hid]["suppressed_cells"])
        except PolicyRefusal as r:
            refusals.append(r.to_dict())
            ledger.append("refusal", **r.to_dict(), request="stratified_count", policy_hash=policies[hid].digest)
        finally:
            con.close()
    by_width: dict = {}
    for a in answers.values():
        table = by_width.setdefault(a["age_band_years"], {})
        for cell in a["cells"]:
            key = tuple((k, v) for k, v in cell.items() if k != "count")
            table[key] = table.get(key, 0) + cell["count"]
    combined = {(f"{w}y" if w else "no_age_band"): [{**dict(k), "count": v}
                                                     for k, v in sorted(t.items(), key=lambda kv: str(kv[0]))]
                for w, t in by_width.items()}
    return {"query": q.to_dict(), "per_hospital": answers, "combined_by_age_band_width": combined,
            "refusals": refusals}
