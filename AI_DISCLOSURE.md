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
