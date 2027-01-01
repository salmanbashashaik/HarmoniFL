# HarmoniFL · How well can hospitals correct risk estimates after private training?

CS 792 / HLTH 612 · Winter 2027 · Main study E13 · Working draft, 31 December 2026

[View the latest PDF](HarmoniFL_Report.pdf) · [Edit and build the LaTeX report on macOS or Windows](latex/README.md)

**A local correction closed about 89% of the average log-loss gap on the first synthetic network.** Across five further networks of smaller hospitals, the same approach closed between −9% and 36%. That variability matters for a hospital deciding whether it can rely on a simple adjustment after training.

This report uses the project's existing synthetic results. The [training-order study and laptop handoff](report.md) address separate questions. No credentialed eICU outcomes enter the estimates below.

## What a hospital needs to know

A model can rank patients correctly and still assign probabilities that are systematically too low. A hospital can shift the baseline by fitting one number, an intercept, to its own validation outcomes. Adding a constant to each patient's log odds preserves their order. It can correct an overall bias but cannot recover lost discrimination within that hospital.

We asked how much patient-level differential privacy (DP) changes both properties in a shared model of in-hospital mortality, and how much of the change a hospital can address locally.

## Prototype and study design

1. **Prepare comparable inputs.** The [adapters and quality checks](../04-architecture.md) build one local DuckDB database per synthetic hospital using a subset of OMOP. The [cohort](../08-cohort-and-features.md) uses each adult's first ICU stay, requires at least 24 hours and a recorded disposition, and derives 74 features from demographics and first-day measurements. The outcome is death associated with the hospital admission.
2. **Separate fitting from testing.** Within each hospital, the prototype assigns patients to training, validation and test sets in approximately 60/20/20 proportions. The study fixes training length and chooses learning rates on a separate synthetic network. Hospitals fit corrections on validation data and assess them on test data.
3. **Compare training methods.** The [study implementation](../../harmonifl/calstudy.py) compares local training, hierarchical federated training without DP, clipping without noise, and private training at ε of 8, 3 and 1 with δ = 0.00001. Clipping limits the magnitude of a patient's gradient. The clipping-only control carries no DP guarantee.
4. **Compare the same models before and after adjustment.** Each site scores the raw predictions, a shared intercept, its own intercept and its own intercept plus slope. The local corrections stay at the site. The main comparison applies the same adjustment method to both the private and reference models.

The initial simulation used 40 hospitals with 500 to 3,000 stays each and five training seeds. The primary measure is each hospital's log loss, which penalises confident errors. Lower values are better. AUROC measures ranking, where higher values are better. The study averages seeds within hospital and resamples hospitals to estimate paired 95% intervals. The intervals describe variation across these hospitals and do not capture all patient-level uncertainty.

## Results on the first network

| Training method | Mean AUROC | Raw log loss | Log loss after local intercept |
|---|---:|---:|---:|
| Local only | 0.761 | 0.286 | 0.283 |
| Federated reference without DP | 0.814 | 0.266 | 0.259 |
| Federated, clipping only | 0.813 | 0.330 | 0.266 |
| Federated, ε = 8 | 0.811 | 0.329 | 0.265 |
| Federated, ε = 3 | 0.809 | 0.330 | 0.266 |
| Federated, ε = 1 | 0.799 | 0.335 | 0.267 |

Source [Five-seed results and paired intervals](../results/calibration_study_synthetic.md). The clipping threshold was 1. The study requires at least five deaths and five survivors for a hospital's AUROC to count.

At ε = 3 the private model had higher log loss than the federated reference. Its paired excess was **0.065** (95% interval 0.046 to 0.082) before adjustment and **0.007** (0.004 to 0.010) after each site fitted its own intercept. The share closed is approximately 1 − 0.007 / 0.065, or **89%**. These are paired estimates from the source table. Subtracting rounded model averages can give a slightly different result.

The clipping-only control showed nearly the same raw excess log loss (0.064). At these settings, clipping appears to explain much of the probability error. The paired AUROC difference at ε = 3 was −0.004 (−0.007 to −0.002). The local intercept preserves that ranking difference.

## Does the correction generalise?

The [follow-up simulations](../results/calibration_size_and_clipping.md) used two training seeds per network at ε = 3. Each row summarises five 40-hospital networks. Each cost compares the private model with its federated reference.

| Stays per hospital | Mean raw cost at clip norm 1 | Mean cost after local intercept at norm 1 | Range of gap closed | Mean raw cost at norm 5 |
|---|---:|---:|---:|---:|
| 500–3,000 | 0.068 | 0.009 | 83% to 89% | 0.003 |
| 150–900 | 0.034 | 0.027 | −9% to 36% | 0.012 |

A negative share means the reference improved more than the private model. On the network with −9%, the private model's own log loss still fell from 0.324 to 0.304. The number of training steps also changes with hospital size. In a follow-up on the same small-hospital network, changing the learning rate from 0.25 to 0.10 at ten rounds moved the share closed from −9% to 95%. Hospital size alone cannot explain the difference.

The higher clipping threshold reduced average raw log-loss cost in both groups. It did not show the same improvement in ranking. The next evaluation should retain both thresholds and report both measures, including results that run against the initial hypotheses.

## Interpretation and limits

The prototype shows why an average result can be misleading for an individual site. A useful evaluation compares a local model, a federated reference and private training on the same patients, then reports the remaining error after each hospital makes its own adjustment.

The simulations share a data generator that deliberately varies baseline risk. This can favour intercept adjustment. The privacy budgets describe individual training runs. Normalisation statistics, shared recalibration and reported performance summaries fall outside that guarantee. Multiple releases require separate accounting. No result here establishes clinical utility or a privacy guarantee for the entire system.

## Before submission

- Agree on the [six proposed hypotheses](../21-calibration-study.md) and [team responsibilities](team-plan.md). Record the instructor's decision on the study and the comparison methods in the [review log](instructor-review.md).
- Check the supporting literature against original sources and reconcile the report with the approved proposal. The [proposal draft](proposal_draft.md) contains the working bibliography.
- Keep the report synthetic unless the team confirms the applicable access and ethics requirements. For an approved extension, follow the [local runbook](../12-real-eicu-runbook.md) and report real and simulated results separately.
- Complete both [demo rehearsals](rehearsal.md), check each result against its source and review the [AI-use disclosure](../../AI_DISCLOSURE.md).
