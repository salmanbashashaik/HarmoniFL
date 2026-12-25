"""Local data-quality gate (a DataQualityDashboard-inspired subset).

Runs inside the node. Only the check names, pass/fail flags and aggregate rates leave it.
Why it exists: once updates are securely aggregated the coordinator can no longer inspect a
site's contribution, so faulty sites must be caught *before* aggregation, at the node.

Two stages:
  1. `local_checks`: needs nothing but the node's own OMOP data.
  2. `reference_checks`: compares the node with network-wide reference rates that were
     computed under secure aggregation (`reference_contribution` is each node's input).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import duckdb
import numpy as np

from .cohort import CohortSpec, cohort_sql
from .secagg import merge_thin_groups, secure_sum
from .vocab import MEASURES, Vocabulary


@dataclass
class Check:
    name: str
    category: str  # conformance | completeness | plausibility
    value: float
    threshold: float
    passed: bool
    critical: bool = True
    is_count: bool = False  # a raw patient count: released only as pass/fail unless it is 0


def _check(name, category, value, threshold, higher_is_better=True, critical=True, is_count=False) -> Check:
    value = float(value) if value is not None and not np.isnan(value) else 0.0
    passed = value >= threshold if higher_is_better else value <= threshold
    return Check(name, category, round(value, 4), threshold, bool(passed), critical, is_count)


def local_checks(con: duckdb.DuckDBPyConnection, vocab: Vocabulary,
                 spec: CohortSpec = CohortSpec()) -> list[Check]:
    q = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731
    checks = []
    n_codes = q("SELECT count(DISTINCT measurement_source_value) FROM measurement")
    n_mapped_codes = q("SELECT count(DISTINCT measurement_source_value) FROM measurement "
                       "WHERE measurement_concept_id <> 0")
    checks.append(_check("mapping_coverage_codes", "conformance", n_mapped_codes / max(n_codes, 1), 0.95))
    checks.append(_check("mapping_coverage_rows", "conformance",
                         q("SELECT avg((measurement_concept_id <> 0)::INT) FROM measurement"), 0.98))
    present = q("SELECT count(DISTINCT measurement_concept_id) FROM measurement WHERE measurement_concept_id <> 0")
    checks.append(_check("required_measures_present", "completeness", present / len(MEASURES), 0.9))

    expected = ", ".join(f"({vocab.measure_id(m.key)}, {vocab.unit_id(m.ucum)}, {m.plausible[0]}, {m.plausible[1]})"
                         for m in MEASURES)
    unit_ok, worst_plausible = con.execute(f"""
        WITH spec(cid, uid, lo, hi) AS (VALUES {expected}),
        rows AS (SELECT m.unit_concept_id = s.uid AS unit_ok,
                        m.value_as_number BETWEEN s.lo AND s.hi AS plausible, s.cid
                 FROM measurement m JOIN spec s ON s.cid = m.measurement_concept_id)
        SELECT avg(unit_ok::INT), min(p) FROM (
            SELECT cid, avg(unit_ok::INT) AS unit_ok, avg(plausible::INT) AS p FROM rows GROUP BY cid)
    """).fetchone()
    checks.append(_check("unit_conformance", "conformance", unit_ok, 0.99))
    checks.append(_check("value_plausibility_worst_measure", "plausibility", worst_plausible, 0.99))

    checks.append(_check("lab_units_assumed_share", "conformance", q(
        "SELECT coalesce(avg((unit_source_value IS NULL)::INT), 0) FROM measurement "
        "WHERE measurement_source_value NOT IN ('heartrate','respiration','sao2','temperature','systemicsystolic',"
        "'systemicdiastolic','systemicmean','noninvasivesystolic','noninvasivediastolic','noninvasivemean')"),
        0.5, higher_is_better=False, critical=False))
    checks.append(_check("gender_completeness", "completeness",
                         q("SELECT avg((gender_concept_id <> 0)::INT) FROM person"), 0.95, critical=False))
    checks.append(_check("outcome_completeness", "completeness",
                         q("SELECT avg((discharged_to_source_value IS NOT NULL)::INT) FROM visit_occurrence"), 0.95))
    checks.append(_check("measurement_within_visit", "plausibility", q("""
        SELECT avg((m.measurement_datetime BETWEEN v.visit_start_datetime - INTERVAL 1 DAY
                                              AND v.visit_end_datetime + INTERVAL 1 DAY)::INT)
        FROM measurement m JOIN visit_occurrence v USING (visit_occurrence_id)"""), 0.99))
    checks.append(_check("death_before_admission", "plausibility", q("""
        SELECT count(*) FROM death d JOIN visit_occurrence v USING (person_id)
        WHERE d.death_datetime < v.visit_start_datetime"""), 0, higher_is_better=False, is_count=True))
    checks.append(_check("label_leakage_deaths_in_window", "plausibility", q(f"""
        SELECT count(*) FROM ({cohort_sql(spec)}) c
        WHERE c.died AND c.death_datetime < c.t0 + INTERVAL {spec.window_hours} HOUR"""), 0, higher_is_better=False,
        is_count=True))
    return checks


def reference_contribution(con: duckdb.DuckDBPyConnection) -> np.ndarray:
    """[in-hospital deaths, deaths after ICU discharge]; summed across nodes under SecAgg."""
    deaths, ward = con.execute("""
        SELECT count(*), coalesce(sum((d.death_datetime > vd.visit_detail_end_datetime + INTERVAL 1 HOUR)::INT), 0)
        FROM death d JOIN visit_detail vd USING (person_id)
        JOIN visit_occurrence v ON v.visit_occurrence_id = vd.visit_occurrence_id
        WHERE d.death_datetime BETWEEN v.visit_start_datetime AND v.visit_end_datetime + INTERVAL 1 DAY
          AND vd.visit_detail_end_datetime = (SELECT max(visit_detail_end_datetime) FROM visit_detail x
                                              WHERE x.visit_occurrence_id = vd.visit_occurrence_id)""").fetchone()
    return np.array([deaths, ward], dtype=float)


def network_reference(contributions: dict[str, np.ndarray], regions: dict[str, str], min_k: int = 3) -> np.ndarray:
    """Network totals of `reference_contribution`, summed under secure aggregation.

    Hospitals are grouped by region (thin regions merged, as in training); each region's
    aggregator sees only masked vectors and learns the regional total; the coordinator adds
    the regional totals. No party sees one hospital's counts.
    """
    if min_k < 2 or len(contributions) < min_k:
        raise ValueError("Quality reference requires at least min_k hospitals and min_k >= 2")
    groups: dict[str, list[str]] = {}
    for hid in sorted(contributions):
        groups.setdefault(regions[hid], []).append(hid)
    groups = merge_thin_groups(groups, min_k)
    total = np.zeros(2)
    for name, members in sorted(groups.items()):
        total += secure_sum({h: contributions[h] for h in members}, context=f"dq-reference|{name}".encode(),
                            min_k=min_k)
    return np.round(total)


def reference_checks(con: duckdb.DuckDBPyConnection, reference: np.ndarray) -> list[Check]:
    """Flag a site whose share of post-ICU (ward) deaths is far below the network's.

    A site that only records ICU deaths ('label drift') has almost no ward deaths, which a
    marginal mortality rate cannot reveal because sites legitimately differ in prevalence.
    """
    deaths, ward = reference_contribution(con)
    network_share = reference[1] / max(reference[0], 1)
    site_share = ward / max(deaths, 1)
    ratio = site_share / network_share if network_share > 0 else 1.0
    return [_check("ward_death_share_vs_network", "plausibility", ratio, 0.25)]


def gate(checks: list[Check], local: bool = False) -> dict:
    """What a node shares: pass/fail plus aggregate values, never rows.

    Raw counts (`is_count`) leave only as pass/fail: their value is released when it is 0 and
    withheld (None) otherwise, so a small count of patients never leaves the hospital.
    `local=True` is the hospital's own view, with every value.
    """
    out = []
    for c in checks:
        d = asdict(c)
        if c.is_count and c.value != 0 and not local:
            d["value"] = None
        out.append(d)
    return {"passed": all(c.passed for c in checks if c.critical), "checks": out}
