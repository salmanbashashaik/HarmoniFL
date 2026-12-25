<!-- Synthetic data only. calstudy.run on 40-hospital networks (Midwest 14, South 13, West 8, Northeast 4, unknown 1), network seeds 101-105, training seeds 0-1, eps = 3, clip norms 1 and 5, learning-rate grid (0.03, 0.1, 0.25, 0.5, 1.0) on the usual proxy network. No credentialed data. -->

# E13 on ten more synthetic networks: hospital size and clip norm

Five networks of small hospitals (150 to 900 stays) and five of larger ones (500 to 3,000), otherwise the same settings. Costs are log loss or AUROC against the federated model without DP on the same network, averaged over 40 hospitals and 2 seeds. Each cell gives the mean of the five networks and their range.

## Larger hospitals, 500 to 3,000 stays

| Arm | Raw log-loss cost | Cost with own intercept | AUROC cost | Pooled cal. in the large, raw | Smallest quarter beats its own local model (interval below 0) |
|---|---|---|---|---|---|
| ε = 3, C = 1 | +0.068 (+0.060 to +0.079) | +0.009 (+0.007 to +0.011) | -0.008 (-0.013 to -0.005) | +1.44 (+1.35 to +1.57) | 1 of 5 networks |
| Clipping only, C = 1 | +0.065 (+0.058 to +0.075) | +0.008 (+0.007 to +0.010) | -0.003 (-0.006 to +0.000) | +1.41 (+1.33 to +1.53) | 2 of 5 networks |
| ε = 3, C = 5 | +0.003 (+0.001 to +0.004) | +0.004 (+0.002 to +0.005) | -0.010 (-0.014 to -0.008) | +0.06 (-0.03 to +0.16) | 4 of 5 networks |
| Clipping only, C = 5 | +0.002 (+0.000 to +0.003) | +0.001 (+0.000 to +0.002) | -0.002 (-0.004 to -0.001) | +0.11 (+0.02 to +0.20) | 4 of 5 networks |

Share of the raw cost the own intercept closes at ε = 3, C = 1: 86%, 88%, 83%, 89%, 87%.

## Small hospitals, 150 to 900 stays

| Arm | Raw log-loss cost | Cost with own intercept | AUROC cost | Pooled cal. in the large, raw | Smallest quarter beats its own local model (interval below 0) |
|---|---|---|---|---|---|
| ε = 3, C = 1 | +0.034 (+0.011 to +0.048) | +0.027 (+0.012 to +0.037) | -0.027 (-0.051 to -0.004) | +0.60 (+0.51 to +0.72) | 2 of 5 networks |
| Clipping only, C = 1 | +0.035 (+0.015 to +0.049) | +0.028 (+0.014 to +0.035) | -0.017 (-0.031 to -0.007) | +0.61 (+0.52 to +0.71) | 2 of 5 networks |
| ε = 3, C = 5 | +0.012 (+0.002 to +0.018) | +0.013 (+0.003 to +0.021) | -0.024 (-0.052 to -0.006) | -0.31 (-0.36 to -0.27) | 4 of 5 networks |
| Clipping only, C = 5 | -0.000 (-0.006 to +0.003) | +0.002 (-0.000 to +0.004) | -0.003 (-0.003 to -0.002) | -0.01 (-0.05 to +0.03) | 4 of 5 networks |

Share of the raw cost the own intercept closes at ε = 3, C = 1: -9%, 36%, 18%, 20%, 14%.

## Is it hospital size? No: training length

Larger hospitals also take more training steps, so size and training length change together above. This check keeps the hospitals of network 101 and changes only the learning rate or the number of rounds (ε = 3, clip norm 1, 2 seeds, the no-DP model unchanged).

| Hospitals | Learning rate | Rounds | Raw cost | Cost with own intercept | Share closed |
|---|---|---|---|---|---|
| Larger | 0.25 | 4 | +0.019 | +0.016 | 16% |
| Larger | 0.1 | 10 | +0.034 | +0.021 | 40% |
| Larger | 0.25 | 10 (as above) | +0.064 | +0.009 | 86% |
| Larger | 0.1 | 30 | +0.073 | +0.006 | 91% |
| Small | 0.25 | 4 | +0.051 | +0.005 | 91% |
| Small | 0.1 | 10 | +0.052 | +0.003 | 95% |
| Small | 0.25 | 10 (as above) | +0.011 | +0.012 | −9% |
| Small | 0.1 | 30 | +0.030 | +0.013 | 58% |
| Small | 0.25 | 30 | +0.077 | +0.010 | 86% |
| Small | 0.25 | 60 | +0.097 | +0.020 | 79% |

A likely reading: training starts from a 50% risk for everyone, moves down past the true level, and under clipping settles too low. Far from the crossing point, the error is mostly one shift for all patients, which one number can undo. Near it, the raw cost is small and little of what is left is a shift. We did not test this reading directly.

## What it shows

- **How much one on-site number repairs depends on the training settings, not on hospital size as such.** The ten networks alone (83% to 89% for larger hospitals, −9% to 36% for small ones) suggested size; the check above shows either group can land anywhere from about 0% to 90%.
- **A larger clip norm mostly prevents the damage** at these settings: at ε = 3, clip norm 5 instead of 1 cuts the raw cost from +0.068 to +0.003 (larger hospitals) and from +0.034 to +0.012 (small), with a similar AUROC cost. This agrees with published work outside health care ([Bu et al.](https://arxiv.org/abs/2106.07830), [Zhang et al.](https://arxiv.org/abs/2210.08248)). At clip norm 5 an own intercept still lowers log loss, but it does not narrow the gap to the no-DP model.
- **At clip norm 1, clipping explains the raw calibration cost.** Clipping alone costs about as much as clipping plus noise. Noise still accounts for much of the ranking cost, and at clip norm 5 for the cost left at small hospitals.
- **The shared intercept closes more of the gap than the own one** on all ten networks (92% to 99% for larger hospitals, 34% to 104% for small), but it is a release without DP.
- **Whether joining pays for the smallest hospitals is a close call at clip norm 1.** Joining beats their own model clearly in 1 of 5 networks of larger hospitals and 2 of 5 of small ones; at clip norm 5, in 4 of 5 of both.

**How to read "share closed".** Costs compare two models given the same recalibration, and the model without DP also improves with its own intercept (by about 0.010 on these networks). So the share is how much of the *gap* closes. −9% does not mean the correction made predictions worse: on that network the private model's log loss still fell from 0.324 to 0.304.

Limits: one simulator, 2 training seeds, one ε, two clip norms; the training-length check uses one network of each kind.
