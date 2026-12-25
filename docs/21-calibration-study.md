# 21. The core study: what patient-level privacy costs each hospital, and what it can repair (E13)

## Question

> Across real ICU hospitals, what does patient-level differential privacy cost in calibration and in ranking, who pays, and how much can each hospital repair on site?

Calibration and ranking are separated on purpose. Rescaling a hospital's risks keeps its patients in the same order, so on-site recalibration **can** repair calibration and **cannot** change that hospital's AUROC.

## Closest work

| Work | What it shows | What it leaves open |
|---|---|---|
| [Zhang et al. 2022](https://arxiv.org/abs/2210.08248) | DP-SGD miscalibrates models, even logistic regression; per-example clipping is a major cause; recalibration helps | Not federated, not clinical |
| [Private federated post-hoc calibration, 2025](https://arxiv.org/abs/2510.01987) | Federated calibrators with and without user-level DP | Image and text benchmarks; one global calibrator; nothing per client |
| [Protocol choices, 2026](https://arxiv.org/abs/2610.17265) | 49 eICU hospitals, calibration before and after recalibration | No DP |
| [Pfohl et al. 2019](https://arxiv.org/abs/1911.05861) | 31 eICU hospitals with DP | Record-level DP; AUROC only, no calibration |

So "DP hurts calibration" and "clipping is a cause" are **known**. What we add is the per-hospital clinical version: who pays, what is repairable without releasing anything more, and whether joining still beats going alone. We found no paper that does this on eICU; the search was not exhaustive.

## Design

One set of trained models (`harmonifl/calstudy.py`), scored four ways: raw; one shared intercept; each hospital's own intercept; own intercept and slope. The last two are fitted on the hospital's validation patients and stay there.

- **Arms:** local-only, federated without DP, clipping only (DP code, noise off: a control, not private), and ε = 8, 3, 1 per hospital (δ = 1e-5, one stay per patient).
- **No hidden use of validation data:** training stops at a fixed round and learning rates come from the public synthetic proxy network.
- **"Small" hospitals** are the quarter with the fewest training patients, fixed before looking at results. The minimum over hospitals is not used, because it mostly picks out noise.
- **Main measure:** log loss per hospital, paired against the federated model without DP. Also within-hospital AUROC, calibration-in-the-large and slope. Intervals resample hospitals after averaging seeds.

## Hypotheses, written before any run on real eICU

These come from the synthetic results below, so only real data can test them. Agree on them as a team before the run and do not edit them afterwards.

1. **Direction:** the raw model at ε = 3 predicts risks that are too low (pooled calibration-in-the-large above 0).
2. **Cause:** clipping only accounts for at least 80% of the raw log-loss cost at ε = 3.
3. **Repair:** each hospital's own intercept removes at least 80% of that cost.
4. **Not repairable:** the AUROC cost is larger at ε = 1 than at ε = 8.
5. **Worth joining:** at ε = 3, the smallest quarter still has lower log loss than with their own local models (interval below 0).

## Synthetic results (40 hospitals, 500 to 3,000 stays each, 5 seeds)

Full tables: [results/calibration_study_synthetic.md](results/calibration_study_synthetic.md).

| Model | AUROC | Log loss, raw | Log loss, own intercept | Pooled cal. in the large, raw |
|---|---|---|---|---|
| Local-only | 0.761 | 0.286 | 0.283 | −0.19 |
| Federated, no DP | 0.814 | 0.266 | 0.259 | −0.06 |
| Clipping only (not private) | 0.813 | 0.330 | 0.266 | +1.48 |
| ε = 8 | 0.811 | 0.329 | 0.265 | +1.48 |
| ε = 3 | 0.809 | 0.330 | 0.266 | +1.49 |
| ε = 1 | 0.799 | 0.335 | 0.267 | +1.55 |

- **The raw private model badly understates risk.** +1.49 means the odds of death are about 4.4 times what it predicts.
- **Clipping does it, not noise.** Turning the noise off leaves the same damage. A likely reason: deaths are rare and have the largest gradients, so clipping shrinks them most.
- **One number per hospital repairs about 90% of it here** (but see the ten further networks below; cost +0.065 → +0.007 at ε = 3), and it never leaves the hospital. Adding a slope does not help here.
- **Ranking loss is small but permanent:** −0.004 AUROC at ε = 3, −0.014 at ε = 1.
- **Joining still pays for small hospitals** at ε = 3: log loss −0.024 (−0.051 to −0.002) against their own models. The interval is wide and close to 0.

### Ten more networks: size and clip norm

One network is one draw, so E13 was repeated at ε = 3 on ten more ([results](results/calibration_size_and_clipping.md)).

- **On-site repair works for larger hospitals (83% to 89% of the cost, 5 of 5 networks) and not reliably for small ones (−9% to 36%).**
- **Raising the clip norm from 1 to 5 prevents most of the damage** instead of repairing it: raw cost +0.068 → +0.003 (larger) and +0.034 → +0.012 (small), with a similar AUROC cost.

## Addition to the protocol, December 25, 2026, before any run on real eICU

Hypotheses 1 to 5 stand as written and are tested at clip norm 1. The real-data run now also trains every private arm at clip norm 5, to test one more:

6. **Prevention:** at ε = 3, the raw log-loss cost at clip norm 5 is less than half of that at clip norm 1.

The clip norm was chosen on synthetic data only, so it costs no privacy. The ten networks suggest hypothesis 5 may well fail at clip norm 1; it stays as it is.

## Limits

- Synthetic data: one hidden severity drives every feature, and baseline risks differ between hospitals by design, which favours an own-intercept repair.
- ε covers training. Normalisation statistics are secure-aggregated but not DP. The shared intercept is not DP either; the on-site ones are not released.
- Clip norm is fixed at 1.0, and the result depends on it. A check at ε = 3 with clip norms 0.5, 1, 2 and 5, each arm with its own learning rate from the proxy network, on the default 22-hospital network (2 seeds; [results](results/clip_norm_check_synthetic.md); not part of the real-data run): the raw model's log-loss cost fell from +0.035 to +0.022, +0.011 and +0.005, its pooled calibration in the large went from +0.83 and +0.55 to −0.12 and −0.27, and clipping alone cost at least as much as clipping plus noise up to clip norm 2. The AUROC cost did not grow with the clip norm (every interval across 0). So on that network most of the raw cost at clip norm 1 goes away with a larger one, with no visible price in ranking at ε = 3. There the own intercept also repaired only about a third of the cost at clip norm 1, against about 90% on the 40-hospital network above. The chosen learning rate (0.25) comes from a smaller proxy network.
- Intervals cover variation between hospitals, not patient sampling separately.

## Run

```bash
harmonifl calibration --out DIR --seeds 5
```

It reuses `DIR/network` if it exists, for example the one `run_local_eicu.sh` builds on your own machine. On real eICU that script runs it as step 3, right after harmonisation and before the long suite, and `harmonifl share` adds `calibration_study.md` to the shareable summary ([docs/12](12-real-eicu-runbook.md#run)). `calibration_study.md` holds averages over hospitals and pooled calibration only, and each hospital average rests on at least 4 hospitals: one resting on fewer (the smallest quarter of a network under 14 hospitals, or AUROC when few hospitals have 5 test deaths and 5 survivors) is n/a, because with 3 or fewer the end of a 95% bootstrap interval can be one hospital's own value. `calibration_hospitals_PRIVATE.json` has per-hospital values: on real data, never share it.
