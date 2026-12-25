<!-- Synthetic data only. `calstudy.run(DIR, synth.SynthConfig(), seeds=(0, 1), epsilons=(3.0,), clip_norms=(0.5, 1.0, 2.0, 5.0))`: the default synthetic network (regions Midwest 7, South 6, West 5, Northeast 3, unknown 1; 150 to 900 stays; network seed 0), learning rates from the usual proxy network (seed 1000); seeds 0-1; 11 minutes on 2 CPU cores. No credentialed data. -->

# E13 clip-norm check: ε = 3 at clip norms 0.5, 1, 2 and 5

[docs/21](../21-calibration-study.md) fixes the clip norm at 1.0 and lists that as a main limit. This check runs E13's two clipped arms (clipping only, and ε = 3) at each clip norm, each with its own learning rate from the public proxy network, as in E13. It uses the default 22-hospital synthetic network, not docs/21's 40-hospital one, so its clip-norm-1 rows come from a second network, not a repeat.

## Summary

All 22 hospitals; each cost is paired against federated without DP (pooled calibration in the large +0.12, pooled slope 1.26, AUROC 0.815), raw model unless stated; 95% intervals over hospitals.

| Clip norm | Learning rate (clipping only / ε = 3) | Pooled cal. in the large, ε = 3 | Log-loss cost, clipping only | Log-loss cost, ε = 3 | Log-loss cost, ε = 3, own intercept | AUROC cost, ε = 3 |
|---|---|---|---|---|---|---|
| 0.5 | 0.5 / 0.5 | +0.83 | +0.039 (+0.018 to +0.061) | +0.035 (+0.014 to +0.058) | +0.014 (+0.004 to +0.026) | −0.016 (−0.038 to +0.004) |
| 1 | 0.25 / 0.25 | +0.55 | +0.026 (+0.010 to +0.044) | +0.022 (+0.005 to +0.040) | +0.014 (+0.005 to +0.027) | −0.010 (−0.030 to +0.008) |
| 2 | 0.1 / 0.1 | −0.12 | +0.014 (+0.003 to +0.023) | +0.011 (+0.000 to +0.022) | +0.012 (+0.002 to +0.023) | −0.008 (−0.027 to +0.011) |
| 5 | 0.25 / 0.1 | −0.27 | −0.008 (−0.019 to +0.001) | +0.005 (−0.008 to +0.018) | −0.003 (−0.009 to +0.004) | −0.005 (−0.024 to +0.013) |

- **The cost shrinks as the clip norm grows.** At ε = 3 the raw model's log-loss cost falls from +0.035 at 0.5 to +0.005 at 5. Its risks are too low at 0.5 and 1 (pooled calibration in the large +0.83 and +0.55) and somewhat too high at 2 and 5 (−0.12 and −0.27).
- **Clipping, not noise, up to clip norm 2.** Clipping alone costs at least as much as clipping plus noise at 0.5, 1 and 2, and the two arms' calibration in the large agree there (+0.85, +0.56, −0.12 for clipping only). At 5 neither cost is distinguishable from 0.
- **No visible noise price in ranking at ε = 3.** The AUROC cost does not grow with the clip norm, and every interval crosses 0.
- **The own intercept repairs less on this network.** At clip norm 1 it takes the cost from +0.022 to +0.014, about a third, against about 90% on docs/21's 40-hospital network (+0.065 to +0.007). Hospitals here are smaller (150 to 900 stays against 500 to 3,000), so each fits its intercept on fewer validation patients; whether that is the reason was not tested.
- **Caveats.** 2 seeds and wide intervals. At clip norms 2 and 5 the ε = 3 arm chose the grid's smallest learning rate (0.1), so a smaller one might do better. At 5 the two clipped arms used different learning rates, so their difference mixes noise and learning rate. Clipping only at 5 beat the model without DP (log loss −0.008, AUROC +0.007): the choice of learning rate alone moves these figures by about 0.01. The smallest quarter (6 hospitals) has no AUROC figure, because fewer than 4 of them have 5 test deaths and 5 survivors.

## Full tables

22 hospitals, 2 seeds. Hospital averages; "small" is the 6 hospitals with the fewest training patients. A hospital average resting on fewer than 4 hospitals is n/a.

| Model | Recalibration | AUROC | AUROC, small | Log loss | Log loss, small | abs. cal. in the large | Pooled cal. in the large | Pooled slope |
|---|---|---|---|---|---|---|---|---|
| local-only | raw | 0.746 | n/a | 0.385 | 0.445 | 0.45 | -0.54 | 0.69 |
| local-only | site | 0.746 | n/a | 0.357 | 0.416 | 0.45 | +0.11 | 0.71 |
| local-only | site+slope | 0.746 | n/a | 0.357 | 0.423 | 0.43 | +0.09 | 0.80 |
| federated, no DP | raw | 0.815 | n/a | 0.322 | 0.351 | 0.57 | +0.12 | 1.26 |
| federated, no DP | site | 0.815 | n/a | 0.321 | 0.369 | 0.46 | +0.20 | 1.35 |
| federated, no DP | site+slope | 0.815 | n/a | 0.321 | 0.376 | 0.48 | +0.24 | 1.23 |
| federated, no DP | shared | 0.815 | n/a | 0.323 | 0.354 | 0.61 | +0.23 | 1.26 |
| federated, clipping only, C=0.5 | raw | 0.792 | n/a | 0.361 | 0.406 | 1.04 | +0.85 | 1.29 |
| federated, clipping only, C=0.5 | site | 0.792 | n/a | 0.339 | 0.402 | 0.54 | +0.32 | 1.32 |
| federated, clipping only, C=0.5 | site+slope | 0.792 | n/a | 0.341 | 0.410 | 0.52 | +0.32 | 1.33 |
| federated, clipping only, C=0.5 | shared | 0.792 | n/a | 0.333 | 0.361 | 0.55 | +0.24 | 1.29 |
| federated, eps=3, C=0.5 | raw | 0.799 | n/a | 0.357 | 0.405 | 1.03 | +0.83 | 1.20 |
| federated, eps=3, C=0.5 | site | 0.799 | n/a | 0.335 | 0.401 | 0.56 | +0.31 | 1.26 |
| federated, eps=3, C=0.5 | site+slope | 0.799 | n/a | 0.338 | 0.410 | 0.52 | +0.30 | 1.30 |
| federated, eps=3, C=0.5 | shared | 0.799 | n/a | 0.330 | 0.362 | 0.58 | +0.24 | 1.20 |
| federated, clipping only, C=1 | raw | 0.802 | n/a | 0.348 | 0.394 | 0.77 | +0.56 | 1.66 |
| federated, clipping only, C=1 | site | 0.802 | n/a | 0.340 | 0.404 | 0.49 | +0.27 | 1.68 |
| federated, clipping only, C=1 | site+slope | 0.802 | n/a | 0.340 | 0.411 | 0.50 | +0.30 | 1.53 |
| federated, clipping only, C=1 | shared | 0.802 | n/a | 0.336 | 0.372 | 0.53 | +0.23 | 1.66 |
| federated, eps=3, C=1 | raw | 0.805 | n/a | 0.344 | 0.391 | 0.77 | +0.55 | 1.47 |
| federated, eps=3, C=1 | site | 0.805 | n/a | 0.335 | 0.401 | 0.51 | +0.26 | 1.52 |
| federated, eps=3, C=1 | site+slope | 0.805 | n/a | 0.336 | 0.409 | 0.50 | +0.29 | 1.43 |
| federated, eps=3, C=1 | shared | 0.805 | n/a | 0.332 | 0.371 | 0.56 | +0.22 | 1.46 |
| federated, clipping only, C=2 | raw | 0.802 | n/a | 0.335 | 0.366 | 0.38 | -0.12 | 1.78 |
| federated, clipping only, C=2 | site | 0.802 | n/a | 0.336 | 0.390 | 0.42 | +0.16 | 1.84 |
| federated, clipping only, C=2 | site+slope | 0.802 | n/a | 0.330 | 0.388 | 0.45 | +0.23 | 1.49 |
| federated, clipping only, C=2 | shared | 0.802 | n/a | 0.337 | 0.376 | 0.53 | +0.22 | 1.78 |
| federated, eps=3, C=2 | raw | 0.807 | n/a | 0.333 | 0.367 | 0.42 | -0.12 | 1.62 |
| federated, eps=3, C=2 | site | 0.807 | n/a | 0.333 | 0.390 | 0.43 | +0.16 | 1.70 |
| federated, eps=3, C=2 | site+slope | 0.807 | n/a | 0.329 | 0.390 | 0.46 | +0.22 | 1.42 |
| federated, eps=3, C=2 | shared | 0.807 | n/a | 0.334 | 0.377 | 0.55 | +0.22 | 1.62 |
| federated, clipping only, C=5 | raw | 0.822 | n/a | 0.314 | 0.328 | 0.60 | -0.02 | 0.99 |
| federated, clipping only, C=5 | site | 0.822 | n/a | 0.308 | 0.340 | 0.48 | +0.19 | 1.10 |
| federated, clipping only, C=5 | site+slope | 0.822 | n/a | 0.309 | 0.346 | 0.48 | +0.21 | 1.08 |
| federated, clipping only, C=5 | shared | 0.822 | n/a | 0.316 | 0.333 | 0.68 | +0.24 | 0.99 |
| federated, eps=3, C=5 | raw | 0.809 | n/a | 0.327 | 0.351 | 0.53 | -0.27 | 1.07 |
| federated, eps=3, C=5 | site | 0.809 | n/a | 0.318 | 0.365 | 0.47 | +0.14 | 1.18 |
| federated, eps=3, C=5 | site+slope | 0.809 | n/a | 0.318 | 0.368 | 0.47 | +0.16 | 1.13 |
| federated, eps=3, C=5 | shared | 0.809 | n/a | 0.324 | 0.358 | 0.66 | +0.22 | 1.07 |

### Paired cost of DP per hospital (DP minus no DP, same recalibration; 95% interval over hospitals)

Log loss: positive is worse. AUROC: negative is worse; no on-site recalibration can change it. "vs local" is log loss against the hospital's own model, both with site+slope: negative means joining still pays.

| Model | Hospitals | Log loss, raw | Log loss, shared | Log loss, site | Log loss, site+slope | AUROC | vs local |
|---|---|---|---|---|---|---|---|
| federated, clipping only, C=0.5 | all | +0.039 (+0.018 to +0.061) | +0.010 (+0.001 to +0.018) | +0.018 (+0.008 to +0.030) | +0.020 (+0.010 to +0.032) | -0.023 (-0.043 to -0.002) | -0.015 (-0.029 to -0.001) |
| federated, clipping only, C=0.5 | smallest quarter | +0.055 (+0.009 to +0.124) | +0.007 (-0.014 to +0.032) | +0.033 (+0.008 to +0.071) | +0.035 (+0.012 to +0.071) | n/a | -0.012 (-0.041 to +0.019) |
| federated, eps=3, C=0.5 | all | +0.035 (+0.014 to +0.058) | +0.007 (-0.002 to +0.016) | +0.014 (+0.004 to +0.026) | +0.016 (+0.007 to +0.028) | -0.016 (-0.038 to +0.004) | -0.019 (-0.033 to -0.004) |
| federated, eps=3, C=0.5 | smallest quarter | +0.054 (+0.003 to +0.128) | +0.008 (-0.012 to +0.036) | +0.032 (+0.007 to +0.069) | +0.034 (+0.011 to +0.070) | n/a | -0.012 (-0.043 to +0.021) |
| federated, clipping only, C=1 | all | +0.026 (+0.010 to +0.044) | +0.012 (+0.003 to +0.022) | +0.019 (+0.009 to +0.032) | +0.019 (+0.009 to +0.031) | -0.013 (-0.031 to +0.003) | -0.017 (-0.031 to -0.002) |
| federated, clipping only, C=1 | smallest quarter | +0.043 (+0.004 to +0.102) | +0.018 (-0.004 to +0.051) | +0.035 (+0.010 to +0.076) | +0.035 (+0.011 to +0.074) | n/a | -0.012 (-0.044 to +0.025) |
| federated, eps=3, C=1 | all | +0.022 (+0.005 to +0.040) | +0.009 (-0.000 to +0.019) | +0.014 (+0.005 to +0.027) | +0.015 (+0.005 to +0.027) | -0.010 (-0.030 to +0.008) | -0.021 (-0.034 to -0.006) |
| federated, eps=3, C=1 | smallest quarter | +0.040 (-0.004 to +0.101) | +0.017 (-0.008 to +0.051) | +0.032 (+0.004 to +0.072) | +0.033 (+0.006 to +0.071) | n/a | -0.014 (-0.048 to +0.022) |
| federated, clipping only, C=2 | all | +0.014 (+0.003 to +0.023) | +0.013 (+0.003 to +0.024) | +0.015 (+0.005 to +0.025) | +0.009 (-0.000 to +0.019) | -0.012 (-0.029 to +0.004) | -0.026 (-0.040 to -0.012) |
| federated, clipping only, C=2 | smallest quarter | +0.016 (-0.009 to +0.041) | +0.023 (-0.004 to +0.059) | +0.021 (-0.007 to +0.055) | +0.012 (-0.015 to +0.046) | n/a | -0.035 (-0.064 to -0.004) |
| federated, eps=3, C=2 | all | +0.011 (+0.000 to +0.022) | +0.011 (+0.000 to +0.023) | +0.012 (+0.002 to +0.023) | +0.007 (-0.003 to +0.018) | -0.008 (-0.027 to +0.011) | -0.028 (-0.042 to -0.014) |
| federated, eps=3, C=2 | smallest quarter | +0.016 (-0.011 to +0.045) | +0.023 (-0.008 to +0.063) | +0.021 (-0.011 to +0.056) | +0.014 (-0.018 to +0.048) | n/a | -0.033 (-0.068 to +0.006) |
| federated, clipping only, C=5 | all | -0.008 (-0.019 to +0.001) | -0.007 (-0.014 to -0.001) | -0.013 (-0.020 to -0.006) | -0.012 (-0.020 to -0.006) | +0.007 (-0.002 to +0.015) | -0.048 (-0.062 to -0.033) |
| federated, clipping only, C=5 | smallest quarter | -0.023 (-0.051 to +0.002) | -0.021 (-0.039 to -0.005) | -0.029 (-0.050 to -0.012) | -0.030 (-0.047 to -0.015) | n/a | -0.077 (-0.100 to -0.060) |
| federated, eps=3, C=5 | all | +0.005 (-0.008 to +0.018) | +0.001 (-0.006 to +0.008) | -0.003 (-0.009 to +0.004) | -0.004 (-0.013 to +0.004) | -0.005 (-0.024 to +0.013) | -0.039 (-0.054 to -0.024) |
| federated, eps=3, C=5 | smallest quarter | +0.000 (-0.018 to +0.022) | +0.004 (-0.016 to +0.027) | -0.004 (-0.024 to +0.015) | -0.008 (-0.034 to +0.018) | n/a | -0.055 (-0.086 to -0.017) |
