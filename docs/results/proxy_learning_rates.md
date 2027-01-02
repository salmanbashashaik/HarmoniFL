<!-- Synthetic data only. Recomputed 1 January 2027 from commit 4408c61. No hospital data. -->

# E13: learning rates chosen on the proxy network

Each arm takes the rate with the lowest federated validation loss on the synthetic proxy network (seed 1000). The original E13 runs did not archive these choices, so they were recomputed with `experiments._grid_search` over the arms from `calstudy.make_arms`.

| Arm | C = 1 | C = 5 |
|---|---|---|
| Local only | 0.1 | same model |
| Federated, no DP | 0.3 | same model |
| Clipping only | 0.25 | 0.25 |
| ε = 8 | 0.25 | 0.1 |
| ε = 3 | 0.25 | 0.1 |
| ε = 1 | 0.25 | 0.1 |

The rate at C = 1 agrees with the schedule tables in [calibration_size_and_clipping.md](calibration_size_and_clipping.md). Private arms at C = 1 and C = 5 therefore differ in learning rate as well as clip norm. Grids: 0.1, 0.3 and 1.0 without clipping, and 0.03, 0.1, 0.25, 0.5 and 1.0 with it.
