# 7. The data-quality gate

## What it is

A checkpoint between harmonising and training. Each hospital tests its own OMOP data, and a hospital that fails a critical check sits out of training (`gate_excluded` in the results). If every hospital fails, the run stops.

## Why it runs inside the hospital

Once updates are masked by secure aggregation, nobody can inspect one hospital's contribution. A broken site would go unnoticed. So faults have to be caught at the node, before aggregation.

## The checks (`harmonifl/dq.py`)

Modelled on a subset of OHDSI's DataQualityDashboard, in its three categories: conformance, completeness and plausibility.

| Check | Category | Passes when | Critical |
|---|---|---|---|
| `mapping_coverage_codes` | Conformance | ≥ 95% of distinct source codes map to a standard concept | Yes |
| `mapping_coverage_rows` | Conformance | ≥ 98% of measurement rows are mapped | Yes |
| `required_measures_present` | Completeness | ≥ 90% of the 18 measurements appear (at least 17) | Yes |
| `unit_conformance` | Conformance | ≥ 99% of values carry the expected UCUM unit (averaged over measurements) | Yes |
| `value_plausibility_worst_measure` | Plausibility | For every measurement, ≥ 99% of values are in the plausible range | Yes |
| `lab_units_assumed_share` | Conformance | ≤ 50% of lab rows had no unit and needed an assumed one | No (warning) |
| `gender_completeness` | Completeness | ≥ 95% of persons have a gender | No (warning) |
| `outcome_completeness` | Completeness | ≥ 95% of hospital stays have a discharge disposition | Yes |
| `measurement_within_visit` | Plausibility | ≥ 99% of measurements fall within the visit (± 1 day) | Yes |
| `death_before_admission` | Plausibility | No deaths before admission (count = 0) | Yes |
| `label_leakage_deaths_in_window` | Plausibility | No cohort patient died inside the 24-hour input window (count = 0) | Yes |
| `ward_death_share_vs_network` | Plausibility (reference) | The hospital's share of deaths after ICU discharge is at least a quarter of the network's share | Yes |

### The network comparison

A hospital that only records deaths in the ICU ("label drift") has almost no deaths on the ward after ICU discharge. A plain death rate can't reveal this, because hospitals legitimately differ in how sick their patients are. So each hospital contributes two numbers, total in-hospital deaths and deaths after ICU discharge; these are summed across the network **under secure aggregation, region by region** (`network_reference`), so no party sees one hospital's counts; and each hospital compares its own share with the network's share (`reference_contribution`, `reference_checks`).

## What leaves the hospital

`dq.gate()` returns the overall pass/fail and, for each check, its name, category, value, threshold and result. So the **check values leave too**, not only pass/fail (e.g. "97% of codes mapped"). The two checks that are raw patient counts (`death_before_admission`, `label_leakage_deaths_in_window`) leave **only as pass/fail**: their value is released when it is 0 and withheld otherwise, so a small count never leaves. `gate(..., local=True)` is the hospital's own view with every value. No patient rows leave.

## Evidence

On the synthetic network we planted four faults (`synth.inject_fault`):

| Hospital | Fault |
|---|---|
| 1 | Temperatures recorded in Fahrenheit |
| 6 | Creatinine values in µmol/L labelled mg/dL |
| 2 | Local lab names missing from the concept map |
| 7 | Only ICU deaths recorded (label drift) |

The gate excluded exactly hospitals 1, 2, 6 and 7, and flagged no clean hospital (`test_faults_fail_the_gate`).

## What E8 shows so far

E8, 2 seeds, scored on the clean hospitals, no recalibration (so calibration damage stays visible):

| Arm | AUROC | Calibration in the large | Calibration slope | Brier |
|---|---|---|---|---|
| No faults (reference) | 0.780 ± 0.003 | −0.93 ± 0.00 | 1.31 | 0.079 |
| Faulty sites, no gate | 0.788 ± 0.004 | −1.00 ± 0.00 | 1.29 | 0.081 |
| Faulty sites, gate on | 0.774 ± 0.006 | −0.91 ± 0.01 | 1.35 | 0.079 |

- **Ranking:** the faulty sites don't hurt AUROC on clean hospitals; including them even scores slightly higher, probably because their otherwise usable patients add data. Excluding them costs a little.
- **Calibration:** the faulty sites shift calibration-in-the-large by about −0.07 (predicted risks too high) and raise the Brier score; with the gate on, both are back at the no-fault reference.
- All three arms sit near −0.9 because E8 skips recalibration; compare arms with each other, not with 0.

So the honest claim is now: **the gate catches broken sites and keeps their faults from distorting calibration; it doesn't improve ranking.** Two seeds is still thin; run 5 for the report.

## Known gaps

1. ~~The network death-share counts were summed in plain view~~ Fixed in v0.6: secure aggregation per region (#1).
2. ~~Two check values were raw counts that could be under 11~~ Fixed in v0.6: pass/fail only unless 0 (#2).
3. **Thresholds are DataQualityDashboard-style defaults**, not calibrated on real eICU (#25).
4. **E8 has 2 seeds in the demo**; the suite now runs it for every seed and reports calibration-in-the-large (#4). Use 5 seeds for the report.
