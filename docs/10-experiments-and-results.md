# 10. Experiments and results

> All numbers here come from a **synthetic, eICU-shaped network of 15 hospitals** (3 seeds). They show that the software works and how the pieces trade off. They are not clinical evidence.

## The arms

| ID | Setting | Question |
|---|---|---|
| E1 | Each hospital trains alone | Lower bound; how badly small sites do alone |
| E2 | Centralised (all data pooled) | Upper bound |
| E3 | Flat FedAvg (all hospitals → national) | Basic FL |
| E4 | Hierarchical FedAvg (hospital → region → nation) | What the hierarchy costs |
| E5 | E4 + per-tier secure aggregation | Must equal E4 |
| E6 | Record-level DP ε = 3 on all stays | What multi-stay patients do to the guarantee (different cohort) |
| E7 | Patient-level DP, ε ∈ {1, 3, 8} | Main privacy–utility curve |
| E8 | 4 faulty sites, with and without the quality gate, vs a no-fault reference | Harmonisation errors vs DP noise |
| E9 | Thin regions with `min_k = 4`: merge vs keep | Collusion margin vs accuracy |
| E10 | E5 + each hospital's own intercept (kept on site) | Does local baseline risk help? |
| E11 | E7 ε = 3 + site intercepts | Same, with DP |

### Protocol

- Patient-level 60/20/20 splits inside each hospital.
- Every arm tries three learning rates and keeps the one with the lowest federated validation loss. Non-private arms search on real validation data (grid 0.1, 0.3, 1.0). DP arms search on a synthetic proxy network (grid 0.25, 0.5, 1.0) and then train once on the real hospitals.
- 20 national rounds; best federated-validation round kept; intercept-only recalibration on validation data.
- Logistic regression by default.
- Mean ± SD over seeds.

Run it: `harmonifl suite --out runs/suite --seeds 5` (or `harmonifl demo` for a quick version).

## Results (3 seeds, synthetic)

| Arm | AUROC | Worst-hospital AUROC | Calibration slope | Brier | ε |
|---|---|---|---|---|---|
| E1 local only | 0.646 ± 0.005 | 0.487 ± 0.015 | 0.17 ± 0.01 | 0.095 | |
| E2 centralised | 0.735 ± 0.012 | 0.611 ± 0.013 | 0.64 ± 0.04 | 0.083 | |
| E3 flat FedAvg | 0.742 ± 0.004 | 0.621 ± 0.002 | 0.77 ± 0.04 | 0.081 | |
| E4 hierarchical | 0.729 ± 0.004 | 0.601 ± 0.011 | 0.74 ± 0.14 | 0.082 | |
| E5 hierarchical + secure aggregation | 0.729 ± 0.004 | 0.601 ± 0.011 | 0.74 ± 0.14 | 0.082 | |
| E10 E5 + site intercepts | 0.748 ± 0.003 | 0.601 ± 0.011 | 0.74 ± 0.11 | 0.081 | |
| E6 record-level DP (all stays) | 0.764 ± 0.006 | 0.687 ± 0.020 | 0.87 ± 0.21 | 0.082 | 3 |
| E7 patient-level DP | 0.643 ± 0.058 | 0.506 ± 0.083 | 0.39 ± 0.07 | 0.091 | 1 |
| E7 patient-level DP | 0.698 ± 0.004 | 0.555 ± 0.062 | 0.77 ± 0.03 | 0.084 | 3 |
| E11 E7 ε = 3 + site intercepts | 0.718 ± 0.005 | 0.555 ± 0.062 | 0.78 ± 0.02 | 0.082 | 3 |
| E7 patient-level DP | 0.714 ± 0.018 | 0.602 ± 0.039 | 0.83 ± 0.10 | 0.082 | 8 |
| E9 thin regions, merge | 0.698 ± 0.004 | 0.555 ± 0.062 | 0.77 ± 0.03 | 0.083 | 3 |
| E9 thin regions, keep | 0.700 ± 0.004 | 0.553 ± 0.063 | 0.77 ± 0.03 | 0.083 | 3 |

Full output: [results/demo_results.md](results/demo_results.md) (v0.5, 3 seeds). A v0.6 run with 2 seeds, calibration-in-the-large in every row and E8 per seed is in [results/demo_results_v0.6.md](results/demo_results_v0.6.md); its main-arm numbers agree with the table below within seed noise. The networked demo's report is in [results/network_demo_report.md](results/network_demo_report.md).

![Privacy–utility curve](figures/privacy_utility.svg)

![AUROC by arm](figures/arms.svg)

## What the numbers say

- **Going alone is bad for small hospitals.** E1 averages 0.646 and the worst hospital is at 0.487, a coin flip.
- **Federated ≈ pooled.** Flat FedAvg (0.742) matches centralised training (0.735) within seed noise, after both were tuned the same way.
- **The hierarchy costs a little** (0.729 vs 0.742) at the same local compute.
- **Secure aggregation is free in accuracy:** E5 equals E4.
- **DP has a real price.** ε = 8 costs about 0.015 AUROC, ε = 3 about 0.03, and ε = 1 is unstable (0.643 ± 0.058). The worst hospital pays most.
- **Site intercepts help ranking across hospitals** (E10 0.748 vs E5 0.729; E11 0.718 vs E7 0.698) but don't fix the calibration slope (about 0.75). Diagnosis: about 3 deaths per feature on the synthetic network; real eICU has far more.
- **Thin regions:** merging vs keeping makes almost no difference to accuracy here; the difference is in who must be trusted.
- **E6 is not comparable on AUROC** because it trains and tests on all stays. Its point is the weaker privacy unit.

## E8: faults vs the quality gate (2 seeds, clean hospitals only, no recalibration)

| Arm | AUROC | Calibration in the large | Brier |
|---|---|---|---|
| No faults | 0.780 ± 0.003 | −0.93 ± 0.00 | 0.079 |
| Faulty sites, no gate | 0.788 ± 0.004 | −1.00 ± 0.00 | 0.081 |
| Faulty sites, gate on | 0.774 ± 0.006 | −0.91 ± 0.01 | 0.079 |

The faults don't hurt ranking but shift calibration (about −0.07 in calibration-in-the-large) and the Brier score; the gate removes that shift. See [the quality-gate doc](07-data-quality-gate.md#what-e8-shows-so-far). Since v0.6 every table also reports calibration-in-the-large (0 is ideal; negative means predicted risks are too high).

## Audits

See [Privacy](09-privacy.md#audits-audit). Summary: with noise off the one-run auditor finds ε ≥ 0.958; at ε = 1 it finds ε ≥ 0.012 (no violation). LiRA AUC drops from 0.577 to 0.492 with DP at ε = 3. A single patient's gradient is reconstructed exactly; after DP noise it isn't.

## Checks behind the numbers

- Results are identical across three separate processes (deterministic seeding).
- Hierarchical FedAvg with one regional round equals flat FedAvg.
- DP ε matches Opacus' own accountant.
- Federated recalibration matches scikit-learn to a relative 1e-3.
- The networked federation (separate HTTP services) reproduces the simulator's weights to 1e-6 ([docs/17](17-networked-federation.md)).
- 44 automated tests pass.

## What to run next

- E8 over 5 seeds (the suite now runs it for every seed).
- All arms over 5 seeds on real eICU (on your own machine), then share only `shareable_summary.md`.
- A synthetic-data arm (train on pooled DP synthetic data) to compare synthetic vs federated vs central, as discussed with Helen.
