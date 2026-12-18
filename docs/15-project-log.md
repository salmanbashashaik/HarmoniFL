# 15. Project log: how we got here

A chronological record of the work, December 2026. Built with substantial help from an AI assistant (Claude); see [AI_DISCLOSURE.md](../AI_DISCLOSURE.md).

## Step 1: background research

Question: what are the latest ways for hospitals to learn from each other's data without the data reaching other hospitals (DP, synthetic data, different dataset types, local → outer-level learning)?

Output: a deep dive on cross-silo and hierarchical FL, DP, secure aggregation, homomorphic encryption, trusted hardware, synthetic data, attacks, regulation and real deployments. Summary: [02-background-research.md](02-background-research.md).

## Step 2: designing a course project

Question: what system could a 2–3 person health informatics team build to apply that research, with a clear vision?

Scoping: full term (12+ weeks); data access depending on how easy it is; emphasis on privacy/ML engineering and health data standards.

Output: five candidate concepts scored; **HarmoniFL** chosen (22/25). Summary: [03-design-rationale.md](03-design-rationale.md).

## Step 3: building the full stack (v0.1–v0.2)

Because the workspace couldn't reach PhysioNet or Athena, everything was built against a **synthetic eICU-shaped generator** (`synth.py`) with realistic quirks: SI-unit hospitals, multi-stay patients, a thin Northeast region, and four injectable faults.

Built: OMOP subset in DuckDB per hospital, eICU and FHIR adapters, vocabulary and concept map, quality gate, cohort, feasibility counts, pairwise-masking secure aggregation, hierarchical FL, patient-level DP-SGD with Opacus, hash-chained ledger, three audits, experiments E1–E9, CLI, tests, and a pre-commit data guard.

Bugs fixed along the way included: pandas renaming underscore columns, a DuckDB duplicate-key error from an open connection, FHIR datetimes needing a time zone, a false "death before admission" from inconsistent stay ordering, non-determinism from Python's salted `hash()` and unstable SQL row order, and a one-run audit that was too weak to detect anything (fixed by auditing local DP-SGD directly with dense canaries scored by logit).

## Step 4: preparing for real eICU (PhysioNet approval)

Added `harmonize-eicu` (Parquet staging, in-scope labs only, hourly vital medians, a per-hospital stay threshold), `crosssite-check`, `share` (aggregates only, small cells suppressed) and `scripts/run_local_eicu.sh`. Real-data readiness fixes: out-of-scope lab names, missing units (assumed and reported), 5-minute vitals, a too-strict completeness threshold, the gate applied to all arms, implausible values dropped from features.

Rule adopted: the AI assistant never processes credentialed data; credentialed runs happen only on the user's own machine.

## Step 5: the course (CS792/HLTH612, Winter 2027)

From the syllabus: a proposal draft and a term kit (week plan, assignment 1 kit, quiz coverage, demo script, documentation outline, a 34-question oral-defence bank). Both are in [course/](course/). Added the HL7 CDS Hooks service (`cds.py`) so the model reaches the bedside.

## Step 6: making the results trustworthy (v0.3–v0.4)

- Per-arm learning-rate tuning (the untuned centralised baseline had scored below FedAvg).
- Multi-seed aggregation (mean ± SD), SVG figures.
- Federated recalibration; full Platt scaling overfit, so intercept-only became the default.

## Step 7: honest ε and per-hospital calibration (v0.5)

- DP arms tune on a synthetic proxy network and train once on real hospitals, so ε covers one private run (tuning on private data had inflated the real ε up to 3×).
- Per-hospital intercepts kept on site (E10, E11).
- Diagnosis: calibration slopes stay near 0.75 because of about 3 deaths per feature on the synthetic network.
- 29 tests pass.

## Step 8: understanding the project

Explanations of: what the project is, the research question, the risk model, the pipeline (with a diagram), the quality gate, how the dataset is built, the point of the project, and the deployment architecture (with a diagram). Gaps found while explaining:

- the quality gate's reference counts are summed in plain view in the simulator;
- two check values can be small counts;
- E8 is inconclusive;
- the CDS service doesn't wait for hour 24 and assumes the encounter start is ICU admission;
- the whole federation runs in one process.

These are recorded in [13-known-gaps.md](13-known-gaps.md).

## Step 9: meeting with Helen

Prepared a short pitch covering HarmoniFL and the teammates' topics. Notes from the discussion point toward one realistic, layered system (data, policy, query, learning) and a synthetic vs federated vs central comparison. See [14-meetings-and-next-steps.md](14-meetings-and-next-steps.md).

## Step 10: this repository

Documentation for every step, pushed to GitHub with 32 issues in six milestones.

## Step 11: v0.6–v0.8

- **v0.6 known gaps:** secure-aggregated quality-gate reference; raw counts only as pass/fail; the risk card waits for hour 24 and anchors on ICU admission; E8 runs per seed; calibration-in-the-large in every table. E8 with 2 seeds now shows the faulty sites shift calibration (not ranking) and the gate removes the shift.
- **v0.7 realistic federation:** each hospital as its own HTTP service with its own ledger; a coordinator that trains over the network with secure aggregation; identical to the simulator to 1e-6; a 6-process demo; container files (not yet built).
- **v0.8 policy and query:** per-hospital policy files enforced in counts, training and every node request; refusals in the ledger; policy-aware stratified counts as the base for Topics 1 and 2.
- 44 tests pass.
