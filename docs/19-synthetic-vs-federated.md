# 19. Synthetic data vs federated learning vs central training (E12)

The question from the discussion with Helen ("synth vs federated vs model", [docs/14](14-meetings-and-next-steps.md)): if hospitals can't pool patient rows, should they **share differentially private synthetic data** or **train together with federated learning**? And how far is either from **central training on pooled real data** (the simulation-only upper bound)?

## The three routes

| Route | What leaves each hospital | Privacy | Arm |
|---|---|---|---|
| Central | Raw patient rows (not allowed in reality) | None | E2, and the E12 reference |
| Federated | Masked model updates, every round | Patient-level DP-SGD at ε per hospital, plus secure aggregation | E7 |
| Synthetic | One DP synthetic copy of its training patients, once | (ε, δ)-DP per hospital for that single release | E12 |

All three are evaluated the same way: intercept recalibration on the hospitals' real validation data, then scoring on their real test splits. Feature scaling uses the same secure-aggregated statistics for all three.

## How E12 makes synthetic data (`harmonifl/dpsynth.py`)

1. Each feature is binned on **public, fixed cut points** in standardised units (−1.5, −0.5, 0.5, 1.5 → 5 bins). No data-dependent choices, so nothing is spent choosing bins.
2. For each outcome class, the hospital counts its patients per bin of every feature, plus the patients per class: 2 + 2 × 74 × 5 counts.
3. One patient (one row, because only first ICU stays are used) adds 1 to their class count and 1 to one bin of each of the 74 features. So the **L2 sensitivity is √75** under adding or removing one patient.
4. Gaussian noise is added with the **analytic Gaussian mechanism** (Balle & Wang 2018), which is exact for a single release. The noise multiplier is 3.73 at ε = 1, 1.39 at ε = 3 and 0.60 at ε = 8 (δ = 10⁻⁵).
5. Rows are then sampled per class, each feature drawn independently from its noisy marginal and set to the bin centre (a naive-Bayes generator). The number of rows is the noisy class count.
6. The network pools every hospital's synthetic rows and fits one logistic regression. Everything after step 4 is post-processing, so it costs no extra privacy.

The ledger records one `synthetic_release` per hospital and synthesizer (ε, δ, mechanism, sensitivity, noise multiplier, rows, bytes) and a `model_release` for the trained model; the privacy statement lists them.

### A second synthesizer: pairwise marginals on a fixed public tree

E12 also runs `release_tree` at every ε. It works like MST (McKenna, Miklau & Sheldon 2021), with one difference: the tree is fixed in advance from the feature names, so no privacy budget is spent choosing it.

```
outcome ─┬─ age, sex
         └─ <m>_mean (18 measurements) ─┬─ <m>_min
                                         ├─ <m>_max
                                         └─ <m>_missing
```

1. Same public bins as above.
2. The hospital counts its patients per class. Then, for each feature, it builds a 2-way table of that feature against its parent in the tree. That's 2 × 5 cells for the 20 features under the outcome and 5 × 5 for the 54 under a mean.
3. One patient adds 1 to one class count and 1 to one cell of each of the 74 tables. So the **L2 sensitivity is √75 again**, and at a given ε the noise per count is exactly the same as for the first synthesizer.
4. Rows are sampled down the tree. The outcome comes from the noisy class counts. Each feature then comes from its noisy table, given the value already drawn for its parent.
5. Each noisy table becomes conditional probabilities on its own (clipped at 0, plus 0.5, normalised). MST's Private-PGM step, which makes overlapping noisy tables agree, is left out.

What this keeps: the mean, min, max and missing flag of one measurement move together, as in the real rows. What it doesn't: measurements are still independent of each other given the outcome. Min, max and the missing flag only tell you about the outcome through their mean.

The two synthesizers are alternatives: a hospital would release one of them. The simulator runs both as separate arms, the same way E7 runs three values of ε.

## Read the comparison carefully

E12 uses a **different trainer** from E2–E7: a logistic regression fitted to convergence with L2 regularisation, while E2–E7 run a fixed number of SGD rounds. So the suite also runs **"E12 reference: pooled real data, same trainer, no privacy"** every seed:

- **E12 vs its reference** isolates the cost of DP synthetic data.
- **E12 vs E7** compares the two privacy-preserving routes at equal ε, but also mixes in the trainer difference. Don't read it as a pure "synthetic beats federated" result.
- **E2 vs the E12 reference** shows how much the trainer alone matters on pooled real data.

## Results (synthetic network, 2 seeds, same splits)

| Arm | ε per hospital | AUROC | Worst hospital | Cal. slope | Cal. in the large | Brier |
|---|---|---|---|---|---|---|
| E2 central, SGD (no privacy) | — | 0.739 | 0.616 | 0.64 | 0.02 | 0.083 |
| E12 reference: pooled real data, E12's trainer | — | 0.714 | 0.593 | 0.57 | 0.03 | 0.085 |
| E12 reference: pooled real data binned like E12 | — | 0.706 | 0.549 | 0.48 | 0.04 | 0.089 |
| E12 reference: E12's generator, no noise | — | 0.756 | 0.614 | 0.15 | 0.83 | 0.105 |
| **E12 DP synthetic data** | 1 | 0.625 | 0.397 | 0.17 | −0.05 | 0.110 |
| **E12 DP synthetic data** | 3 | 0.760 | 0.610 | 0.26 | 0.31 | 0.099 |
| **E12 DP synthetic data** | 8 | 0.762 | 0.636 | 0.21 | 0.51 | 0.100 |
| E7 federated, patient-level DP | 1 | 0.616 | 0.461 | 0.35 | −0.05 | 0.091 |
| E7 federated, patient-level DP | 3 | 0.696 | 0.532 | 0.78 | −0.01 | 0.083 |
| E7 federated, patient-level DP | 8 | 0.709 | 0.597 | 0.88 | −0.01 | 0.082 |

What it shows:

- **Ranking (AUROC): synthetic data looks better than federated learning at ε ≥ 3 (0.76 vs 0.70–0.71), but not because the data is better.** The same generator *without any noise* already reaches 0.756, above every model trained on the real rows (0.71–0.74). The generator samples features independently within each outcome class, which builds in a naive-Bayes structure. With few deaths and highly correlated features (mean, min and max of the same measurement), that structure generalises better here than a logistic regression fitted to the real, correlated rows. The synthetic network makes this especially easy: one latent severity score drives the features.
- **DP noise is almost free at ε ≥ 3 and very costly at ε = 1** (0.756 → 0.760 at ε = 3, → 0.625 at ε = 1, worst hospital 0.40). At ε = 1 the noise (std ≈ 32 per count) swamps the few deaths each hospital has.
- **Probabilities: synthetic data is clearly worse.** Calibration slopes of 0.15–0.26 (predictions far too extreme), calibration-in-the-large up to 0.8, and Brier 0.099–0.110, against slopes of 0.78–0.88 and Brier 0.082–0.083 for federated DP at ε = 3–8. For a risk card, where the number shown matters, federated learning wins.
- **Communication:** the synthetic route uploads once (a few hundred kB per hospital); federated learning uploads every round.

So on this synthetic network: if you need good *ranking* at ε ≥ 3, DP synthetic data is competitive; if you need trustworthy *probabilities*, or ε near 1, federated learning is better. Whether the ranking result survives on real eICU, with richer dependencies between features, is the real question.

## Tree vs class-conditional synthesizer (small synthetic network, 5 seeds)

This comparison uses the `harmonifl build-synthetic --small` network: 6 hospitals with 83–249 training patients each, 2–28 of whom died. Both synthesizers run on the same splits and seeds, and E12's trainer is used throughout. A seed changes the training randomness and the synthesizers' noise, not the patient splits. This is a different, smaller network from the table above, so compare rows only within this table. Full table with every SD: [results/e8_e12_5_seeds.md](results/e8_e12_5_seeds.md).

| Arm | ε per hospital | AUROC | Worst hospital | Cal. slope | Cal. in the large | Brier |
|---|---|---|---|---|---|---|
| E12 reference: pooled real data, E12's trainer | — | 0.786 | 0.840 | 0.56 | −0.13 | 0.072 |
| E12 reference: pooled real data binned like E12 | — | 0.759 | 0.790 | 0.48 | −0.08 | 0.074 |
| E12 reference: class-conditional generator, no noise | — | 0.866 ± 0.017 | 0.849 | 0.15 | −1.33 | 0.099 |
| E12 reference: tree generator, no noise | — | 0.853 ± 0.016 | 0.830 | 0.28 | −0.81 | 0.091 |
| **Class-conditional** DP synthetic data | 1 | 0.628 ± 0.102 | 0.637 | 0.16 | −0.45 | 0.104 |
| **Tree** DP synthetic data | 1 | 0.650 ± 0.201 | 0.618 | 0.15 | −0.29 | 0.095 |
| **Class-conditional** DP synthetic data | 3 | 0.779 ± 0.051 | 0.728 | 0.21 | −0.75 | 0.104 |
| **Tree** DP synthetic data | 3 | 0.738 ± 0.105 | 0.680 | 0.33 | −0.28 | 0.086 |
| **Class-conditional** DP synthetic data | 8 | 0.844 ± 0.023 | 0.823 | 0.17 | −1.18 | 0.103 |
| **Tree** DP synthetic data | 8 | 0.830 ± 0.019 | 0.809 | 0.31 | −0.82 | 0.096 |

What it shows:

- **Without noise, the tree generator ranks about as well (0.853 vs 0.866; ahead in 2 of 5 seeds) and is better calibrated** (slope 0.28 vs 0.15, higher in every seed; Brier 0.091 vs 0.099). In the class-conditional generator's rows, a measurement's mean, min and max each carry the outcome signal independently. A model trained on those rows counts the same evidence three times, so its probabilities come out too extreme. In the tree's rows, min, max and the missing flag depend on the outcome only through their mean, so each measurement counts once.
- **Keeping the within-measurement correlations doesn't remove the advantage over training on real rows** (0.853–0.866 vs 0.786). So that advantage most likely comes from what both generators still share: measurements are independent of each other given the outcome, on a network where one latent severity score drives every measurement.
- **Under DP, the tree generator ranks slightly worse at ε = 3 and 8 and has the worst single runs.** At ε = 8 it scores 0.830 vs 0.844 and is ahead in 1 of 5 seeds. At ε = 3 it scores 0.738 vs 0.779 and is ahead in 2 of 5 seeds; one seed collapses to 0.55. At ε = 1 both are unreliable (per-seed AUROC 0.51–0.78 class-conditional, 0.32–0.82 tree); the tree is ahead in 4 of 5 seeds but has the one run below chance. Both get the same noise per count (std ≈ 12 at ε = 3), but the tree puts the outcome into only 20 of its 74 tables, against all 74 for the class-conditional synthesizer. So it has fewer independent noisy looks at the outcome to average over. Its 5 × 5 tables also spread each hospital's few patients over more cells.
- **The tree's calibration advantage survives DP at ε = 3 and 8** (slope 0.31–0.33 vs 0.17–0.21, Brier 0.086–0.096 vs 0.103–0.104). **But calibration stays the synthetic route's weak point with either synthesizer:** with noise, the slopes are 0.15–0.33 (1 is ideal).

These hospitals are tiny. At ε ≤ 3, noise of std ≈ 12 or more per count swamps their 2–28 training deaths: a hospital's synthetic death count can come out as 0 or as 50. Across seeds the spread at ε ≤ 3 is as large as the gaps between the two synthesizers, so read the ranking differences as tendencies. Compared with two seeds, the tree's ε = 3 collapse turns out to be one seed in five, and at ε = 1 the tree is ahead more often than not. Seed 3 at ε = 1 first scored 0.50 for both synthesizers because intercept recalibration diverged; that is fixed ([results](results/e8_e12_5_seeds.md)).


## Limits

- The class-conditional generator keeps each feature's distribution per outcome class but **ignores correlations between features**. The tree generator keeps those within a measurement but still treats measurements as independent given the outcome. Its tree is fixed by hand from the feature names rather than chosen from data (MST spends budget to choose it), and it skips MST's Private-PGM step, so its overlapping noisy tables don't have to agree.
- Values are bin centres, so within-bin detail is lost.
- The synthetic network's outcome depends on one latent severity score that drives many features. That makes a naive-Bayes generator look better here than it would on real eICU, where dependencies are richer. Treat these numbers as a check that the route works, not as evidence about real hospitals.
- ε covers the one release per hospital. Feature scaling (secure-aggregated, not DP) and validation-based recalibration are outside it, as for the other arms.
- The same patient at several hospitals composes across releases (k·ε), as for E7.

## Run it

```bash
harmonifl demo --out runs/demo                  # includes E12 at eps 1, 3, 8, both synthesizers
harmonifl suite --out runs/suite --no-synthetic # skip it
```

Tests: `tests/test_dpsynth.py` checks the noise calibration against the analytic bound, the sensitivity of one patient, determinism, the post-processing, and the ledger entries. For the tree synthesizer it also checks three things: the tree comes from the feature names alone; removing any one patient moves exactly 75 counts by 1, matching the stated √75 and the first synthesizer's noise; and it keeps a correlation between two summaries of one measurement that the class-conditional generator drops.
