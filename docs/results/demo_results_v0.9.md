<!-- Synthetic demo network, 2 seeds, `harmonifl suite` at v0.9 (dev). The two extra E12 reference rows (binned, no-noise generator) were added after this run and come from `experiments.run_e12` on the same network, splits and seeds; their ± is omitted. No credentialed data. -->

# HarmoniFL results

Hospitals: 15; excluded by the DQ gate: 0. Values are mean ± SD over seeds; each arm's learning rate was chosen on federated validation loss.

| Experiment | seeds | AUROC | worst-hospital AUROC | cal. slope | cal. in the large | Brier | eps (max) | lr chosen |
|---|---|---|---|---|---|---|---|---|
| E1 local-only | 2 | 0.648 ± 0.005 | 0.490 ± 0.021 | 0.17 ± 0.01 | -0.11 ± 0.00 | 0.096 ± 0.000 |  | 0.3 |
| E2 centralized | 2 | 0.739 ± 0.014 | 0.616 ± 0.015 | 0.64 ± 0.06 | 0.02 ± 0.03 | 0.083 ± 0.001 |  | 0.3 |
| E3 flat FedAvg | 2 | 0.744 ± 0.005 | 0.620 ± 0.000 | 0.75 ± 0.01 | 0.01 ± 0.01 | 0.081 ± 0.000 |  | 0.3 |
| E4 hierarchical | 2 | 0.728 ± 0.006 | 0.596 ± 0.009 | 0.79 ± 0.16 | 0.01 ± 0.04 | 0.081 ± 0.001 |  | 0.3, 1 |
| E5 hier+SecAgg | 2 | 0.728 ± 0.006 | 0.596 ± 0.009 | 0.79 ± 0.16 | 0.01 ± 0.04 | 0.081 ± 0.001 |  | 0.3, 1 |
| E10 E5 + site intercepts | 2 | 0.747 ± 0.001 | 0.596 ± 0.009 | 0.78 ± 0.12 | -0.05 ± 0.03 | 0.081 ± 0.001 |  | 0.3, 1 |
| E6 record-level DP eps=3 (all stays) | 2 | 0.766 ± 0.007 | 0.687 ± 0.029 | 0.81 ± 0.25 | -0.16 ± 0.04 | 0.082 ± 0.002 | 3.00 | 0.5, 1 |
| E7 patient-level DP eps=1 | 2 | 0.616 ± 0.050 | 0.461 ± 0.041 | 0.35 ± 0.02 | -0.05 ± 0.10 | 0.091 ± 0.003 | 1.00 | 0.25 |
| E7 patient-level DP eps=3 | 2 | 0.696 ± 0.001 | 0.532 ± 0.067 | 0.78 ± 0.01 | -0.01 ± 0.06 | 0.083 ± 0.000 | 3.00 | 0.5 |
| E11 E7 eps=3 + site intercepts | 2 | 0.716 ± 0.005 | 0.532 ± 0.067 | 0.80 ± 0.01 | -0.06 ± 0.07 | 0.082 ± 0.000 | 3.00 | 0.5 |
| E7 patient-level DP eps=8 | 2 | 0.709 ± 0.023 | 0.597 ± 0.055 | 0.88 ± 0.05 | -0.01 ± 0.03 | 0.082 ± 0.001 | 8.00 | 0.5, 1 |
| E9 thin regions merge (min_k=4) | 2 | 0.696 ± 0.001 | 0.534 ± 0.070 | 0.78 ± 0.00 | -0.01 ± 0.06 | 0.083 ± 0.000 | 3.00 | 0.5 |
| E9 thin regions keep (min_k=4) | 2 | 0.697 ± 0.001 | 0.530 ± 0.069 | 0.79 ± 0.02 | -0.01 ± 0.06 | 0.083 ± 0.000 | 3.00 | 0.5 |
| E12 reference: pooled real data, same trainer, no privacy | 2 | 0.714 ± 0.000 | 0.593 ± 0.000 | 0.57 ± 0.00 | 0.03 ± 0.00 | 0.085 ± 0.000 |  |  |
| E12 reference: pooled real data binned like E12, no privacy | 2 | 0.706 | 0.549 | 0.48 | 0.04 | 0.089 |  |  |
| E12 reference: same generator, no noise, no privacy | 2 | 0.756 | 0.614 | 0.15 | 0.83 | 0.105 |  |  |
| E12 DP synthetic data, pooled eps=1 | 2 | 0.625 ± 0.010 | 0.397 ± 0.138 | 0.17 ± 0.03 | -0.05 ± 0.15 | 0.110 ± 0.003 | 1.00 |  |
| E12 DP synthetic data, pooled eps=3 | 2 | 0.760 ± 0.001 | 0.610 ± 0.059 | 0.26 ± 0.02 | 0.31 ± 0.01 | 0.099 ± 0.000 | 3.00 |  |
| E12 DP synthetic data, pooled eps=8 | 2 | 0.762 ± 0.001 | 0.636 ± 0.013 | 0.21 ± 0.00 | 0.51 ± 0.23 | 0.100 ± 0.001 | 8.00 |  |

Notes: E6 trains and tests on *all* stays (a different cohort), so compare its privacy unit, not its AUROC, with E5/E7. Non-private arms tune on real validation data; DP arms tune on a public synthetic proxy network and train once on the real hospitals, so their epsilon covers one private run. E10/E11 reuse E5/E7's model with each hospital's own intercept, fitted and kept on site. E12 trains on pooled DP synthetic data (one release per hospital at the same epsilon as E7), so compare it with E7 at equal epsilon and with E2. Figures: `figures/privacy_utility.svg`, `figures/arms.svg`.

## E8: harmonisation faults vs the DQ gate (evaluated on clean hospitals only)

Injected: {1: 'temp_fahrenheit', 6: 'creat_unit_mislabel', 2: 'local_lab_names', 7: 'label_drift'}. Gate excluded: [1, 2, 6, 7]. No recalibration, so calibration damage stays visible.

| Experiment | seeds | AUROC | worst-hospital AUROC | cal. slope | cal. in the large | Brier | eps (max) | lr chosen |
|---|---|---|---|---|---|---|---|---|
| E8 reference: no faults | 2 | 0.780 ± 0.003 | 0.603 ± 0.002 | 1.31 ± 0.01 | -0.93 ± 0.00 | 0.079 ± 0.000 |  | 0.1 |
| E8 faulty sites, no DQ gate | 2 | 0.788 ± 0.004 | 0.631 ± 0.020 | 1.29 ± 0.01 | -1.00 ± 0.00 | 0.081 ± 0.000 |  | 0.1 |
| E8 faulty sites, DQ gate on | 2 | 0.774 ± 0.006 | 0.588 ± 0.007 | 1.35 ± 0.01 | -0.91 ± 0.01 | 0.079 ± 0.000 |  | 0.1 |

## Privacy audits

- One-run audit, noise OFF: eps lower bound 0.958 (auditor has power: True).
- One-run audit, DP eps=1.00: eps lower bound 0.012 (violation: False).
- LiRA, no DP: AUC 0.577, TPR@0.1%FPR 0.0073; with DP eps=3: AUC 0.492, TPR@0.1%FPR 0.0027.
- Gradient inversion (cosine to best-matching real record): A_single_patient_gradient 1.000, B_one_hospital_update 0.719, C_regional_secagg_sum 0.504, D_single_patient_gradient_with_dp -0.421, baseline_random_direction_vs_hospital 0.234.
