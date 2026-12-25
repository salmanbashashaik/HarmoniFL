<!-- Synthetic data only. `calstudy.run` with regions Midwest 14, South 13, West 8, Northeast 4, unknown 1; 500 to 3,000 stays; network seed 42; seeds 0-4. No credentialed data. -->

# E13: the cost of patient-level DP, and what a hospital can repair

40 hospitals, 5 seeds. Hospital averages; "small" is the 10 hospitals with the fewest training patients.

| Model | Recalibration | AUROC | AUROC, small | Log loss | Log loss, small | abs. cal. in the large | Pooled cal. in the large | Pooled slope |
|---|---|---|---|---|---|---|---|---|
| local-only | raw | 0.761 | 0.757 | 0.286 | 0.255 | 0.33 | -0.19 | 0.75 |
| local-only | site | 0.761 | 0.757 | 0.283 | 0.246 | 0.28 | -0.04 | 0.74 |
| local-only | site+slope | 0.761 | 0.757 | 0.282 | 0.252 | 0.28 | -0.05 | 0.85 |
| federated, no DP | raw | 0.814 | 0.833 | 0.266 | 0.218 | 0.46 | -0.06 | 0.90 |
| federated, no DP | site | 0.814 | 0.833 | 0.259 | 0.213 | 0.28 | -0.04 | 0.97 |
| federated, no DP | site+slope | 0.814 | 0.833 | 0.260 | 0.219 | 0.29 | -0.04 | 0.92 |
| federated, no DP | shared | 0.814 | 0.833 | 0.265 | 0.217 | 0.46 | -0.03 | 0.90 |
| federated, clipping only | raw | 0.813 | 0.834 | 0.330 | 0.254 | 1.44 | +1.48 | 1.37 |
| federated, clipping only | site | 0.813 | 0.834 | 0.266 | 0.224 | 0.28 | +0.05 | 1.36 |
| federated, clipping only | site+slope | 0.813 | 0.834 | 0.266 | 0.229 | 0.28 | +0.05 | 1.25 |
| federated, clipping only | shared | 0.813 | 0.834 | 0.270 | 0.224 | 0.39 | -0.02 | 1.37 |
| federated, eps=8 | raw | 0.811 | 0.830 | 0.329 | 0.254 | 1.44 | +1.48 | 1.32 |
| federated, eps=8 | site | 0.811 | 0.830 | 0.265 | 0.224 | 0.28 | +0.05 | 1.32 |
| federated, eps=8 | site+slope | 0.811 | 0.830 | 0.266 | 0.228 | 0.28 | +0.05 | 1.22 |
| federated, eps=8 | shared | 0.811 | 0.830 | 0.269 | 0.224 | 0.40 | -0.02 | 1.32 |
| federated, eps=3 | raw | 0.809 | 0.829 | 0.330 | 0.255 | 1.45 | +1.49 | 1.29 |
| federated, eps=3 | site | 0.809 | 0.829 | 0.266 | 0.224 | 0.28 | +0.05 | 1.29 |
| federated, eps=3 | site+slope | 0.809 | 0.829 | 0.266 | 0.229 | 0.28 | +0.04 | 1.21 |
| federated, eps=3 | shared | 0.809 | 0.829 | 0.270 | 0.225 | 0.40 | -0.02 | 1.29 |
| federated, eps=1 | raw | 0.799 | 0.821 | 0.335 | 0.259 | 1.51 | +1.55 | 1.09 |
| federated, eps=1 | site | 0.799 | 0.821 | 0.267 | 0.225 | 0.28 | +0.05 | 1.11 |
| federated, eps=1 | site+slope | 0.799 | 0.821 | 0.268 | 0.229 | 0.28 | +0.04 | 1.12 |
| federated, eps=1 | shared | 0.799 | 0.821 | 0.271 | 0.226 | 0.41 | -0.02 | 1.08 |

## Paired cost of DP per hospital (DP minus no DP, same recalibration; 95% interval over hospitals)

Log loss: positive is worse. AUROC: negative is worse; no on-site recalibration can change it. "vs local" is log loss against the hospital's own model, both with site+slope: negative means joining still pays.

| Model | Hospitals | Log loss, raw | Log loss, shared | Log loss, site | Log loss, site+slope | AUROC | vs local |
|---|---|---|---|---|---|---|---|
| federated, clipping only | all | +0.064 (+0.046 to +0.082) | +0.004 (+0.002 to +0.007) | +0.007 (+0.005 to +0.010) | +0.006 (+0.003 to +0.009) | -0.001 (-0.004 to +0.001) | -0.016 (-0.024 to -0.009) |
| federated, clipping only | smallest quarter | +0.036 (+0.001 to +0.069) | +0.007 (+0.001 to +0.013) | +0.011 (+0.004 to +0.019) | +0.010 (+0.001 to +0.019) | +0.000 (-0.005 to +0.006) | -0.024 (-0.051 to -0.003) |
| federated, eps=8 | all | +0.064 (+0.045 to +0.081) | +0.004 (+0.002 to +0.007) | +0.007 (+0.004 to +0.010) | +0.006 (+0.002 to +0.009) | -0.003 (-0.005 to -0.000) | -0.016 (-0.024 to -0.010) |
| federated, eps=8 | smallest quarter | +0.036 (+0.001 to +0.069) | +0.007 (+0.001 to +0.013) | +0.011 (+0.004 to +0.019) | +0.010 (+0.001 to +0.019) | -0.003 (-0.007 to +0.001) | -0.024 (-0.051 to -0.003) |
| federated, eps=3 | all | +0.065 (+0.046 to +0.082) | +0.004 (+0.002 to +0.007) | +0.007 (+0.004 to +0.010) | +0.006 (+0.003 to +0.009) | -0.004 (-0.007 to -0.002) | -0.016 (-0.024 to -0.009) |
| federated, eps=3 | smallest quarter | +0.037 (+0.002 to +0.071) | +0.008 (+0.001 to +0.013) | +0.011 (+0.004 to +0.019) | +0.010 (+0.001 to +0.019) | -0.004 (-0.009 to +0.001) | -0.024 (-0.051 to -0.002) |
| federated, eps=1 | all | +0.070 (+0.051 to +0.088) | +0.006 (+0.004 to +0.008) | +0.008 (+0.006 to +0.011) | +0.008 (+0.005 to +0.011) | -0.014 (-0.018 to -0.011) | -0.014 (-0.022 to -0.007) |
| federated, eps=1 | smallest quarter | +0.041 (+0.004 to +0.077) | +0.009 (+0.003 to +0.014) | +0.012 (+0.004 to +0.020) | +0.011 (+0.002 to +0.020) | -0.012 (-0.018 to -0.006) | -0.023 (-0.050 to -0.001) |
