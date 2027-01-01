# Proposal review and evidence log

Use the [main proposal](proposal_draft.md) for E13. The [short proposal](proposal.md) covers hospital training order. Carry that study as a separate comparison if the team retains it. The official LEARN template and the team's final source checks remain outstanding.

## Transfer checklist

| Section | Check before submission |
|---|---|
| Main question | Explain why ranking and calibration can change independently. Use paired hospital log loss as the primary E13 measure and AUROC for ranking. |
| Design | State the cohort, site selection, 60/20/20 split, proxy tuning, local validation and held-out tests. Keep training seeds separate from independent network draws. |
| Results | Use the [paired estimates](../results/calibration_study_synthetic.md) for differences. Check the [follow-up networks](../results/calibration_size_and_clipping.md) for cases where the gap widened. |
| Privacy | Distinguish the training budget from normalisation, shared corrections and reported metrics. Explain repeated releases. |
| Responsibilities | Compare the [team plan](team-plan.md) with actual contributions. Record approvals, template version, citation style and length limits. |

## Checks against primary sources

OpenAI Codex reviewed the passages below on 31 December 2026. The locations identify support for specific claims. They do not certify the full bibliography or record student review.

| Source and location | What the source supports | Limit on the claim |
|---|---|---|
| [McMahan et al. (2017)](https://proceedings.mlr.press/v54/mcmahan17a/mcmahan17a.pdf), Algorithm 1 | Clients train from a shared model and the server weights their updates by local example count. | The laptop handoff follows a sequential path. |
| [Pollard et al. (2018)](https://www.nature.com/articles/sdata2018178), Table 1 and preceding paragraph | The database covers 200,859 unit encounters across 208 hospitals. | Encounters and unique patients have different denominators. Our synthetic sample sizes are separate. |
| [Pfohl et al. (2019)](https://arxiv.org/pdf/1911.05861), pp. 1–2 | The authors study two prediction tasks across 31 eICU hospitals and define adjacency at the record level. | Check the protected unit before comparing privacy budgets. |
| [Zhang et al. (2022)](https://arxiv.org/pdf/2210.08248), abstract | The authors identify clipping as a source of miscalibration and evaluate post-training scaling on vision and language tasks. | This motivates the control. It cannot predict the size of the effect in an ICU. |
| [Bu et al.](https://arxiv.org/pdf/2106.07830), pp. 9–10, Figure 5 | For a CIFAR-10 model, calibration improved at a larger clipping norm under the paper's learning-rate schedule. | The learning rate also varied. Avoid a universal threshold recommendation. |
| [Maddock et al.](https://arxiv.org/pdf/2510.01987), Table 1 and p. 4 | The authors study post-hoc calibration with user-level privacy. Neighbouring datasets differ by one user's data. | Specify what one user means before relating the method to hospital patients. |
| [Sheller et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7387485/), Figure 1 | The authors distinguish institutional and cyclic incremental learning from federated training in medical imaging. | This supports the terminology in the training-order study. |

## Team sign-off

Before submission, assign a reviewer to each retained claim. Record the reviewer, date, version and supporting page or table. Check the remaining entries in the [working bibliography](proposal_draft.md#references), remove unsupported claims and reconcile inline citations with the final reference list. Include the applicable [AI disclosure](../../AI_DISCLOSURE.md).
