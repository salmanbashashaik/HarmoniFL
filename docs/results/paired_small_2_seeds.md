<!-- Synthetic data only, no credentialed data. Seeds 0-1 on `dev`, December 2026: `harmonifl build-synthetic --out RUN --small`, then `harmonifl suite --out RUN --seeds 2 --no-audits --no-faults`; tables regenerated from its results.json. -->

# Every arm's measures, and federated minus centralised: the small network, 2 seeds

An example of the tables `harmonifl suite` now writes to `results.md` and `harmonifl share` to `shareable_summary.md` ([docs/10](../10-experiments-and-results.md#protocol)). The network is the 6-hospital `--small` network (seed 0); as `harmonifl suite` does, the DP arms tuned their learning rate on a default-size synthetic proxy network (seed 1000). No hospital failed the quality gate. Every arm was tested on the same 257 patients, except E6 (291 ICU stays). E1–E5, E7 at ε = 1 and E12 at ε = 3 equal the [earlier run on this network](reliability_small_2_seeds.md) in every column it had; E7 at ε = 3 and 8 chose other learning rates there, because that run tuned on a small proxy network.

Without DP, federated training (E3–E5, E10) ranks at least as well as centralised training here (AUROC +0.008 to +0.019), with an AUPRC 0.011 to 0.017 lower. With patient-level DP the AUROC gap to centralised training is 0.07 at ε = 8 and 0.17 at ε = 1, and larger for the worst hospital (0.16 to 0.25). Two seeds and 257 test patients: these show what the tables hold, not estimates.

## Every arm

| Experiment | seeds | AUROC | AUPRC | worst-hospital AUROC | cal. slope | cal. in the large | Brier | ECE | eps (max) | lr chosen |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 local-only | 2 | 0.748 ± 0.034 | 0.257 ± 0.015 | 0.637 ± 0.124 | 0.58 ± 0.18 | -0.24 ± 0.14 | 0.072 ± 0.004 | 0.054 ± 0.006 |  | 0.3, 1 |
| E2 centralized | 2 | 0.834 ± 0.001 | 0.321 ± 0.010 | 0.875 ± 0.015 | 0.84 ± 0.11 | -0.18 ± 0.04 | 0.068 ± 0.002 | 0.028 ± 0.011 |  | 0.1, 0.3 |
| E3 flat FedAvg | 2 | 0.842 ± 0.000 | 0.305 ± 0.004 | 0.878 ± 0.004 | 1.07 ± 0.04 | -0.12 ± 0.01 | 0.066 ± 0.000 | 0.049 ± 0.000 |  | 0.3 |
| E4 hierarchical | 2 | 0.853 ± 0.016 | 0.304 ± 0.002 | 0.875 ± 0.000 | 1.01 ± 0.09 | -0.16 ± 0.03 | 0.066 ± 0.001 | 0.029 ± 0.011 |  | 0.3, 1 |
| E5 hier+SecAgg | 2 | 0.853 ± 0.016 | 0.304 ± 0.002 | 0.875 ± 0.000 | 1.01 ± 0.09 | -0.16 ± 0.03 | 0.066 ± 0.001 | 0.029 ± 0.011 |  | 0.3, 1 |
| E10 E5 + site intercepts | 2 | 0.850 ± 0.018 | 0.310 ± 0.015 | 0.875 ± 0.000 | 1.07 ± 0.10 | -0.14 ± 0.03 | 0.065 ± 0.001 | 0.018 ± 0.003 |  | 0.3, 1 |
| E6 record-level DP eps=3 (all stays) | 2 | 0.748 ± 0.023 | 0.191 ± 0.017 | 0.683 ± 0.065 | 0.74 ± 0.15 | 0.01 ± 0.09 | 0.072 ± 0.000 | 0.048 ± 0.013 | 3.00 | 0.25, 0.5 |
| E7 patient-level DP eps=1 | 2 | 0.666 ± 0.007 | 0.229 ± 0.018 | 0.627 ± 0.004 | 0.29 ± 0.03 | -0.12 ± 0.45 | 0.083 ± 0.007 | 0.069 ± 0.019 | 1.00 | 0.25 |
| E7 patient-level DP eps=3 | 2 | 0.712 ± 0.033 | 0.218 ± 0.007 | 0.672 ± 0.018 | 0.59 ± 0.08 | -0.14 ± 0.11 | 0.073 ± 0.002 | 0.050 ± 0.006 | 3.00 | 0.5 |
| E11 E7 eps=3 + site intercepts | 2 | 0.728 ± 0.041 | 0.223 ± 0.002 | 0.672 ± 0.018 | 0.61 ± 0.12 | -0.15 ± 0.15 | 0.074 ± 0.003 | 0.051 ± 0.022 | 3.00 | 0.5 |
| E7 patient-level DP eps=8 | 2 | 0.761 ± 0.022 | 0.234 ± 0.027 | 0.716 ± 0.012 | 1.02 ± 0.06 | -0.14 ± 0.11 | 0.070 ± 0.001 | 0.022 ± 0.003 | 8.00 | 0.5 |
| E9 thin regions merge (min_k=4) | 2 | 0.712 ± 0.033 | 0.218 ± 0.007 | 0.672 ± 0.018 | 0.59 ± 0.08 | -0.14 ± 0.11 | 0.073 ± 0.002 | 0.050 ± 0.006 | 3.00 | 0.5 |
| E9 thin regions keep (min_k=4) | 2 | 0.723 ± 0.032 | 0.223 ± 0.001 | 0.681 ± 0.020 | 0.60 ± 0.08 | -0.15 ± 0.12 | 0.073 ± 0.002 | 0.048 ± 0.008 | 3.00 | 0.5 |
| E12 reference: pooled real data, same trainer, no privacy | 2 | 0.786 ± 0.000 | 0.313 ± 0.000 | 0.840 ± 0.000 | 0.56 ± 0.00 | -0.13 ± 0.00 | 0.072 ± 0.000 | 0.052 ± 0.000 |  |  |
| E12 reference: pooled real data binned like E12, no privacy | 2 | 0.759 ± 0.000 | 0.242 ± 0.000 | 0.790 ± 0.000 | 0.48 ± 0.00 | -0.08 ± 0.00 | 0.074 ± 0.000 | 0.049 ± 0.000 |  |  |
| E12 reference: same generator, no noise, no privacy | 2 | 0.857 ± 0.007 | 0.309 ± 0.020 | 0.835 ± 0.018 | 0.14 ± 0.00 | -1.01 ± 0.16 | 0.104 ± 0.002 | 0.098 ± 0.009 |  |  |
| E12 reference: tree generator, no noise, no privacy | 2 | 0.855 ± 0.017 | 0.308 ± 0.042 | 0.828 ± 0.019 | 0.28 ± 0.01 | -0.75 ± 0.27 | 0.090 ± 0.006 | 0.075 ± 0.005 |  |  |
| E12 DP synthetic data, pooled eps=1 | 2 | 0.626 ± 0.067 | 0.193 ± 0.093 | 0.662 ± 0.088 | 0.14 ± 0.11 | -0.30 ± 0.38 | 0.097 ± 0.005 | 0.092 ± 0.002 | 1.00 |  |
| E12 tree DP synthetic data, pooled eps=1 | 2 | 0.663 ± 0.035 | 0.185 ± 0.051 | 0.632 ± 0.031 | 0.20 ± 0.09 | -0.39 ± 0.28 | 0.099 ± 0.017 | 0.094 ± 0.014 | 1.00 |  |
| E12 DP synthetic data, pooled eps=3 | 2 | 0.801 ± 0.006 | 0.265 ± 0.008 | 0.732 ± 0.073 | 0.20 ± 0.03 | -0.54 ± 0.08 | 0.099 ± 0.000 | 0.089 ± 0.004 | 3.00 |  |
| E12 tree DP synthetic data, pooled eps=3 | 2 | 0.671 ± 0.169 | 0.161 ± 0.082 | 0.568 ± 0.209 | 0.22 ± 0.22 | -0.19 ± 0.20 | 0.089 ± 0.002 | 0.067 ± 0.001 | 3.00 |  |
| E12 DP synthetic data, pooled eps=8 | 2 | 0.854 ± 0.028 | 0.345 ± 0.017 | 0.813 ± 0.004 | 0.19 ± 0.00 | -1.39 ± 0.45 | 0.106 ± 0.001 | 0.097 ± 0.004 | 8.00 |  |
| E12 tree DP synthetic data, pooled eps=8 | 2 | 0.820 ± 0.023 | 0.244 ± 0.031 | 0.777 ± 0.018 | 0.25 ± 0.05 | -1.19 ± 0.15 | 0.104 ± 0.008 | 0.084 ± 0.008 | 8.00 |  |

## Federated minus centralised, paired by seed

Each federated arm on E2's cohort (E3–E5, E7, E9–E11) minus E2, seed by seed: mean ± SD of the differences. Every seed tests the same patients, so the SD shows how much training varies, not how much the test set could. Higher is better for AUROC, AUPRC and worst-hospital AUROC, lower for Brier and ECE; a calibration slope of 1 and calibration in the large (the calibration intercept with the slope fixed at 1) of 0 are ideal. An arm a hospital's policy left a hospital out of is tested on fewer patients and isn't paired.

| Arm minus E2 | seeds | AUROC | AUPRC | worst-hospital AUROC | cal. slope | cal. in the large | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| E3 flat FedAvg | 2 | +0.008 ± 0.000 | -0.016 ± 0.006 | +0.003 ± 0.019 | +0.23 ± 0.07 | +0.06 ± 0.03 | -0.002 ± 0.002 | +0.020 ± 0.011 |
| E4 hierarchical | 2 | +0.019 ± 0.015 | -0.017 ± 0.008 | -0.000 ± 0.015 | +0.17 ± 0.02 | +0.02 ± 0.06 | -0.001 ± 0.002 | +0.001 ± 0.022 |
| E5 hier+SecAgg | 2 | +0.019 ± 0.015 | -0.017 ± 0.008 | -0.000 ± 0.015 | +0.17 ± 0.02 | +0.02 ± 0.06 | -0.001 ± 0.002 | +0.001 ± 0.022 |
| E10 E5 + site intercepts | 2 | +0.016 ± 0.017 | -0.011 ± 0.005 | -0.000 ± 0.015 | +0.23 ± 0.01 | +0.04 ± 0.07 | -0.003 ± 0.002 | -0.011 ± 0.008 |
| E7 patient-level DP eps=1 | 2 | -0.168 ± 0.006 | -0.092 ± 0.028 | -0.248 ± 0.011 | -0.55 ± 0.08 | +0.06 ± 0.41 | +0.015 ± 0.004 | +0.041 ± 0.008 |
| E7 patient-level DP eps=3 | 2 | -0.122 ± 0.032 | -0.103 ± 0.003 | -0.203 ± 0.004 | -0.25 ± 0.03 | +0.03 ± 0.07 | +0.006 ± 0.001 | +0.022 ± 0.004 |
| E11 E7 eps=3 + site intercepts | 2 | -0.107 ± 0.040 | -0.098 ± 0.012 | -0.203 ± 0.004 | -0.23 ± 0.02 | +0.03 ± 0.12 | +0.006 ± 0.001 | +0.023 ± 0.012 |
| E7 patient-level DP eps=8 | 2 | -0.073 ± 0.021 | -0.087 ± 0.018 | -0.159 ± 0.003 | +0.18 ± 0.05 | +0.04 ± 0.08 | +0.003 ± 0.001 | -0.006 ± 0.007 |
| E9 thin regions merge (min_k=4) | 2 | -0.122 ± 0.032 | -0.103 ± 0.003 | -0.203 ± 0.004 | -0.25 ± 0.03 | +0.03 ± 0.07 | +0.006 ± 0.001 | +0.022 ± 0.004 |
| E9 thin regions keep (min_k=4) | 2 | -0.111 ± 0.032 | -0.098 ± 0.010 | -0.195 ± 0.005 | -0.24 ± 0.02 | +0.03 ± 0.09 | +0.006 ± 0.001 | +0.019 ± 0.003 |
