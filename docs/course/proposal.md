# Can a hospital trust a model trained somewhere else?

> This covers the project's second study, hospital training order. The main question is in [docs/21](../21-calibration-study.md), and the main proposal draft is [proposal_draft.md](proposal_draft.md).

**HarmoniFL · CS 792 / HLTH 612 · University of Waterloo · Winter 2027**

Krish Patel, Shaik Salman Basha and Hrutil Patel

## Project summary

A hospital might allow researchers to run code on its own infrastructure while prohibiting transfer of patient records. Even if model transfer is permitted, the next hospital may measure the same lab in different units or treat a different patient population. We propose a reproducible test of what happens when a shared model moves across sites. Our prototype asks each hospital whether it can participate and evaluates the final model at a site excluded from training.

The project studies synthetic adult ICU admissions. It does not require clinical records, hospital credentials or clinical deployment. Our intended users are informatics researchers and hospital analysts choosing a collaboration method.

## Main question and hypotheses

**With training effort held approximately constant, how much does reversing hospital order change performance at a previously unseen hospital?**

1. A model that visits sites sequentially may favour the distribution of the last site. Compare paired forward and reverse runs. Measure changes in earlier hospitals’ test loss during the final cycle.
2. A site can detect a mapping error yet lose useful data by excluding an entire hospital. Compare detection, AUROC and probability error separately.
3. A hospital may allow a cohort feasibility response while prohibiting model transfer. Verify that the release rules are enforced independently.

## Prior work and contribution

[McMahan et al. (2017)](https://proceedings.mlr.press/v54/mcmahan17a.html) describe learning from decentralized data by combining locally computed updates. [Sheller et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7387485/) compare federated and incremental training in medical imaging. [Pollard et al. (2018)](https://doi.org/10.1038/sdata.2018.178) describe the eICU database that inspired the fixture schema. These papers establish relevant precedents. Our contribution is a repeatable comparison of training order, hospital participation rules and data quality in a common ICU prototype. We do not claim the first implementation of these techniques.

## Design and deliverables

- Each worker reads a local DuckDB database containing an OMOP subset. Two adapters map eICU-shaped tables and FHIR R4 resources to common identifiers and units. Synthetic purpose-specific consent determines which patients may contribute to the distributed study.
- The coordinator asks for the permitted feasibility response and obtains weights only from eligible participants. A separate target hospital receives the final model and returns summary scores. All worker traffic runs on one machine for this demonstration.
- An experimental harness rotates held-out sites and compares sequential, averaged, pooled and generated-feature training. A separate matched experiment introduces four data errors and a local training noise condition.
- The deliverables are source code, automated tests, an interactive presentation, a PDF fallback, a technical report and commands to reproduce the experiments. The secondary CDS Hooks service demonstrates a possible interface using synthetic observations.

## Evaluation and risks

The primary outcome is the absolute paired difference in target AUROC. Secondary outcomes include direction of the change, Brier score, earlier-site log loss and fault detection. Report all directions and losses even when they contradict expectations. The data simulator allows controlled interventions but cannot establish clinical effectiveness. Repeated seeds share patients. We will treat the results as exploratory and avoid interpreting repeated seeds as independent hospitals.

Demonstration acceptance requires a held-out hospital excluded from fitting and normalization, an export refusal enforced locally, consent filtering, no patient-row transfer through the message protocol, tests for the four injected faults and reproducible aggregate output. The project makes no claim of formal privacy for transferred weights or readiness for patient care.

## Team plan and resources

Proposed responsibilities are Krish for data interoperability and evaluation, Salman for model training and orchestration, and Hrutil for policy checks and verification. These are planning assignments. The written submission should describe each member’s actual work.

A CPU laptop supports the simulation using Python, PyTorch, DuckDB and Opacus. No paid infrastructure is budgeted. Reserve week 8 for proposal review, weeks 9–10 for design feedback, week 11 for frozen experiments and rehearsal, week 12 for both live demonstrations and week 13 for documentation and individual defence. The team will review every reference and disclose AI support under the course policy.

[Technical report at the course snapshot](https://github.com/KrishPatel13/HarmoniFL/blob/bc00a1a6793637027d8662e125e49ad395770e6a/docs/course/report.md) · [AI disclosure](../../AI_DISCLOSURE.md)
