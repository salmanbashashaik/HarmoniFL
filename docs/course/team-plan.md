# HarmoniFL · Decisions for the next team meeting

Working plan, 31 December 2026 · [Issue #27](https://github.com/salmanbashashaik/HarmoniFL/issues/27) · [December meeting notes](../14-meetings-and-next-steps.md)

## Recommended scope

Lead with [E13](../21-calibration-study.md). How much do patient-level privacy controls change probability estimates and ranking at each hospital, and how much can a local correction recover? Keep the [training-order comparison](report.md) as a secondary study. Use the [laptop handoff](handoff.md) to demonstrate how one hospital can evaluate a frozen model without fitting it.

Use synthetic evidence for the working report. The [public demo adapter check](../results/eicu-demo-validation.md) tests data conversion. It provides no estimate of predictive performance on the credentialed database.

## Decisions to make together

| Decision | Evidence so far | What would settle it |
|---|---|---|
| Main study | The [proposal](proposal_draft.md) names E13. | Record agreement on the six hypotheses, measures and clipping thresholds before any real-data run. |
| Third comparison | [E12](../19-synthetic-vs-federated.md) uses pooled source records as a simulation reference. A frozen model transferred without local fitting answers a different question. | Ask which comparison the instructor intended. Hold the prediction target, eligible patients and feature window fixed. |
| Data scope | Synthetic results are available. Group membership was approved separately from the topic. | Record topic feedback and the ethics and access decision in the [review log](instructor-review.md). Continue with synthetic work while the decision is open. |
| Demonstration | The laptop run used manually transferred files. The HTTP services ran on a single machine. | Rehearse the [live demonstration](rehearsal.md) in both formats. Describe each experiment according to what it ran. |

## Responsibilities and checks

| Layer | Lead and status | Show the team |
|---|---|---|
| Data | Salman, proposed | Trace a measurement from source units to the common representation and explain a quality rejection. |
| Policy | Hrutil, proposed | Show that withdrawing permission blocks a release and explain the limits of the verification. |
| Query | Krish, [confirmed 27 December](https://github.com/salmanbashashaik/HarmoniFL/issues/27#issuecomment-8132364989) | Preview a supported count and an ambiguous question. Explain why previewing spends no release budget. |
| Learning | Salman, proposed | Explain the paired comparison with the non-private reference and why a site intercept preserves rank. |

The laptop operators' A, B and C labels describe the rehearsal only. Agree separately on who reviews the E13 tables, checks references and records demo timings. Each member should be able to explain the design and limitations.

## Order of work

1. Confirm owners and the primary question. Review the [unsent instructor request](instructor-review.md) together.
2. Check the [proposal sources](proposal-review.md) and reproduce the main result from the paired estimates. Keep instructor decisions and changes dated.
3. Rehearse the synthetic demonstration. Record failures and repeat any missed checks. Only add a live multi-machine deployment if the agreed scope needs it.
4. If the team proceeds with credentialed analysis, follow the [local runbook](../12-real-eicu-runbook.md) and [data rules](../../CONTRIBUTING.md). Start with one seed and review quality exclusions and overlap before the full study. Keep restricted records and local outputs off GitHub.

OpenAI Codex helped organise this plan. Proposed assignments and scope still need team confirmation.
