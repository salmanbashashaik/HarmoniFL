# AI-use disclosure

This project was developed with substantial help from a generative AI assistant (Claude, by Anthropic), in line with the CS792/HLTH612 GenAI policy.

## What the assistant did

- Ran two literature deep dives (privacy-preserving collaboration between hospitals; designing a course-sized system) and summarised them ([docs/02](docs/02-background-research.md), [docs/03](docs/03-design-rationale.md)).
- Wrote most of the code in `harmonifl/`, the tests, the scripts and the documentation in `docs/`.
- Drafted the course proposal and term kit ([docs/course](docs/course/)).
- Ran the synthetic experiments and audits reported in [docs/10](docs/10-experiments-and-results.md).

## What the assistant did not do

- It never accessed, processed or saw credentialed PhysioNet data (eICU-CRD or MIMIC). It worked only with code, synthetic data and aggregate outputs. Credentialed runs are done by credentialed team members on their own machines.
- It did not make decisions for the team about scope, topics or ownership.

## The team's responsibilities

- Verify every reference before citing it; some figures in the research summaries came from secondary sources.
- Review and understand every line of code and every claim.
- Be able to explain the design and results without AI in the individual oral defence.

## Course integration and issue follow-ups · December 2026

OpenAI Codex assisted with the fork's synthetic experiments, implementation, tests, issue-specific branches, integration with dev and the local recalibration analysis. It also prepared the status index, proposal materials, presentation and results narrative. The combined branch was tested on CPU using code and synthetic fixtures. No credentialed patient records were accessed. The team must review the code and citations, verify course requirements and identify actual contributions before submission. The individual assessments remain the students' own work.

## Count tools and their test questions · December 2026

Claude wrote the code, tests and documentation in pull requests #79 to #85 and in the one that adds diagnoses, and ran the comparison of the count preview with local language models. It chose the codes in the [16 diagnosis groups](docs/06-harmonisation.md#diagnoses-16-broad-groups), starting from AHRQ's public categories. No clinician has checked them. It also wrote seven of the question lists in [docs/questions](docs/questions/README.md) and chose the right answers for the paper titles. Three of the seven are lists of 60 new test questions. Claude had helped build the preview before it worded them, so questions from people would be stronger evidence. No credentialed patient records were accessed. The team must check the diagnosis groups, questions, answers and results before relying on them.

## Handoff and calibration reports · 31 December 2026

OpenAI Codex compared the synthetic evaluation receipt with the handoff code, reconstructed the expected output digest, calculated the model differences and drafted the documentation updates. It summarised existing E13 tables without rerunning the training experiments. It did not receive the original evaluation file or any credentialed patient data.

## Athena coverage audit · 1 January 2027

OpenAI Codex drafted the local coverage command, synthetic test and licensing guidance for issue #17. The synthetic test does not establish coverage on a licensed Athena export.

On 2 January 2027 Codex ran the audit locally on the downloaded Athena export and documented the aggregate results. No patient records were used.
