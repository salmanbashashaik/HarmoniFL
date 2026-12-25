<!-- Synthetic data only, no credentialed data. Seeds 0-1 on `dev`, December 2026. Made by calling `experiments.run_suite` directly, as in "Reproduce". -->

# Reliability diagram: E1–E7 and E12 on the small network, 2 seeds

The source of [figures/reliability.svg](../figures/reliability.svg). The network is the 6-hospital `harmonifl build-synthetic --small` network (seed 0). Its public proxy network for DP tuning uses the same small configuration (seed 1000). No hospital failed the quality gate. The pooled test set has 257 patients, so each decile holds about 26 and its observed rate moves in steps of about 0.04: read the shape, not the decimals.

| Experiment | seeds | AUROC | worst-hospital AUROC | cal. slope | cal. in the large | Brier | eps (max) | lr chosen |
|---|---|---|---|---|---|---|---|---|
| E1 local-only | 2 | 0.748 ± 0.034 | 0.637 ± 0.124 | 0.58 ± 0.18 | -0.24 ± 0.14 | 0.072 ± 0.004 |  | 0.3, 1 |
| E2 centralized | 2 | 0.834 ± 0.001 | 0.875 ± 0.015 | 0.84 ± 0.11 | -0.18 ± 0.04 | 0.068 ± 0.002 |  | 0.1, 0.3 |
| E3 flat FedAvg | 2 | 0.842 ± 0.000 | 0.878 ± 0.004 | 1.07 ± 0.04 | -0.12 ± 0.01 | 0.066 ± 0.000 |  | 0.3 |
| E4 hierarchical | 2 | 0.853 ± 0.016 | 0.875 ± 0.000 | 1.01 ± 0.09 | -0.16 ± 0.03 | 0.066 ± 0.001 |  | 0.3, 1 |
| E5 hier+SecAgg | 2 | 0.853 ± 0.016 | 0.875 ± 0.000 | 1.01 ± 0.09 | -0.16 ± 0.03 | 0.066 ± 0.001 |  | 0.3, 1 |
| E7 patient-level DP eps=1 | 2 | 0.666 ± 0.007 | 0.627 ± 0.004 | 0.29 ± 0.03 | -0.12 ± 0.45 | 0.083 ± 0.007 | 1.00 | 0.25 |
| E7 patient-level DP eps=3 | 2 | 0.715 ± 0.037 | 0.670 ± 0.015 | 0.64 ± 0.15 | -0.09 ± 0.18 | 0.073 ± 0.002 | 3.00 | 0.25, 0.5 |
| E7 patient-level DP eps=8 | 2 | 0.791 ± 0.020 | 0.755 ± 0.042 | 1.04 ± 0.02 | -0.13 ± 0.10 | 0.069 ± 0.000 | 8.00 | 0.5, 1 |
| E12 DP synthetic data, pooled eps=3 | 2 | 0.801 ± 0.006 | 0.732 ± 0.073 | 0.20 ± 0.03 | -0.54 ± 0.08 | 0.099 ± 0.000 | 3.00 |  |
| E12 tree DP synthetic data, pooled eps=3 | 2 | 0.671 ± 0.169 | 0.568 ± 0.209 | 0.22 ± 0.22 | -0.19 ± 0.20 | 0.089 ± 0.002 | 3.00 |  |

What the figure shows:

- Federated training without DP (E3–E5) and with ε = 8 follows the diagonal within the noise of 26 patients per decile (slopes 1.01–1.07).
- E7 at ε = 1 and both E12 synthesizers at ε = 3 are overconfident. Their highest deciles are predicted at 0.51 (E7, ε = 1), 0.79 (E12 class-conditional) and 0.50 (E12 tree), where the observed death rates were 0.21, 0.29 and 0.15.
- Local-only training (E1) puts its lowest decile at a predicted 0.003, where the observed rate was 0.10.

## Reproduce

```python
from harmonifl import experiments, synth

cfg = synth.SynthConfig(seed=0, regions={"Midwest": 2, "South": 2, "West": 2}, n_unknown_region=0,
                        stays_per_hospital=(200, 350))  # the --small network
experiments.run_suite("runs/reliability", cfg, seeds=(0, 1), audits=False, faults=False)
```

The suite writes `runs/reliability/figures/reliability.svg`; `harmonifl figures --run runs/reliability` redraws it from `results.json`. About 8 minutes on 2 CPU cores.
