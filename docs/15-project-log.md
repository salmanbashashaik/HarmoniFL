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

## Step 12: review, scheduling and E12

- Krish opened 33 pull requests (#37–#69); all were reviewed (findings to Salman only). #69 passes 108 tests with the optional Flower and OpenDP libraries installed.
- An hourly scheduled task now reviews new pull requests and works through a queue on `dev` until January 4.
- E12: one DP synthetic-data release per hospital vs federated DP at equal ε, with three no-privacy references that separate the data route, the trainer and the generator's structure ([docs/19](19-synthetic-vs-federated.md)).
- Fixed a pandas crash on unmapped lab codes (the same one-line fix as #54).
- In-process secure aggregation survives dropped hospitals: double masking with Shamir shares of each hospital's key and self-mask seed (#10; over HTTP next).
- The same recovery over HTTP: a share round (shares encrypted to each holder under a second key pair per node) and a reveal round; a node shut down mid-round leaves the exact sum of the others (#10).
- Mutual TLS between hospital nodes and the coordinator: `harmonifl pki init` issues a local CA's certificates; a node answers only the coordinator's certificate, and the coordinator only nodes of its own network (#9).
- E12's second synthesizer: pairwise marginals on a fixed public tree, at the same √75 sensitivity and noise as the first. Without noise it ranks as well and is better calibrated; under DP on the small network the class-conditional one ranks better (#18).
- E8 and E12 over 5 seeds ([results](results/e8_e12_5_seeds.md)). E8: in every seed the faulty sites shift calibration and the gate removes the shift, without improving ranking (#4). E12 on the small network: the tree synthesizer stays better calibrated and ranks slightly worse at ε = 3 and 8 (#18).
- Intercept recalibration no longer diverges for a model whose risks are far off: a Newton step that leaves the bracket of intercepts already seen becomes a bisection. Before, seed 3 of E12 at ε = 1 scored AUROC 0.50 with both synthesizers.
- A reliability diagram per arm (`figures/reliability.svg`): observed death rate against mean predicted risk in each decile of the pooled test set, from the same bins as the expected calibration error. Only the simulator draws it; nothing new leaves a hospital node.
- Randomised tests for secure aggregation: every group size from 1 to 24 with random thresholds, vector lengths, value ranges and dropouts. The sum is bit for bit the unmasked fixed-point sum, and no coordinate of a masked vector is left unmasked or correlates with its input. They catch two deliberate bugs the fixed tests missed: half of each mask left at zero, and truncating instead of rounding to fixed point (#10).
- A tutorial for new teammates ([docs/20](20-tutorial.md)): install, tests, both demos, policies, a query and the ledger, each step run as written; a test keeps its commands valid as the command line changes.
- The data guard works as the pre-commit hook CONTRIBUTING.md installs. Before, git skipped the hook because the script wasn't executable, and with `chmod +x` it had no shebang, so the shell ran it and refused every commit. It also checks files given as arguments, which it used to ignore.
- Found while writing the tutorial: count queries and feasibility counts seed their Laplace noise with 0, so the noise can be removed ([docs/13](13-known-gaps.md#privacy-doc)).
- Count noise is now fresh: each hospital draws it from operating-system randomness for every query answer and feasibility count, and a node's `/count` ignores any seed in the request. DP-SGD's training noise is still seeded from the run's seed, which on the network the coordinator chooses ([docs/13](13-known-gaps.md#privacy-doc)).
- DP-SGD on a hospital node is now fresh too: for every training request the node seeds Opacus' Poisson sampling and noise with operating-system randomness instead of the coordinator's seed. Without DP the networked model still equals the simulator's to 1e-6; under DP only ε matches. The simulator keeps seeded noise, so its numbers are unchanged.
- Count noise is exact discrete Laplace noise: whole numbers drawn with the sampler of Canonne, Kamath and Steinke (2020) from the operating system's cryptographic generator, so the floating-point attacks on Laplace samplers (Mironov 2012) don't apply to feasibility counts, `harmonifl query` or a node's `/count`.
- A hospital node no longer seeds DP-SGD at all: torch keeps only 32 bits of a seed, so all 2^32 could be tried. For every training request it fills all 624 words of the generator's state (19,968 bits) from the operating system.
- Over mutual TLS the coordinator accepts each node only as the hospital its certificate names. Every node certificate is valid for the same host names, so before, any node's key could pose as any hospital. A node that reports another hospital, a certificate that changes partway through, or one hospital answering twice now stops the study before anything is released (#9).
- Each hospital, and the coordinator, can make its own key with `harmonifl pki request` and send only a signing request; `pki init --requests` signs that key without ever holding it, after checking the request's signature, name and key type, and decides the certificate's use and host names itself, so a request can't ask for a client certificate. Before, whoever ran `pki init` held every hospital's private key (#9).
- A node's evaluation summary gives its test-set size and death rate only if its test deaths and survivors are each 0 or at least its policy's `min_cell`. Before, the coordinator learned every hospital's exact number of test deaths (1 to 9 on the demo network). Its metrics can still give the counts back: with one death, AUROC and AUPRC together give the number of survivors ([docs/13](13-known-gaps.md#privacy-doc)).
- A hospital node no longer draws DP-SGD's Poisson sampling or noise from torch's generator, a Mersenne Twister, which isn't cryptographic: both come from the operating system's cryptographic generator, and each noise value is the sum of four Gaussian samples, halved, as Opacus' `secure_mode` does against floating-point attacks, without the `torchcsprng` that `secure_mode` needs. The simulator keeps its seeds, so no reported number changes.
- 100 tests pass.

## Step 13: count questions, diagnoses and the handoff rehearsal

- Merged on 29 December after review and a trial merge of all ten open pull requests (610 tests passed): #72, #78–#85 one by one, and #86 through `dev`, because GitHub reported a conflict that git doesn't have. The merged tree is identical to the tested one.
- New in `main`: count questions read by fixed rules, with an optional local language model; counts by 16 broad diagnosis groups; warnings for patients counted twice and for tables too detailed to add up; the real-data runner on Windows; the sequential handoff; the draft letter to the instructor (not sent).
- Fixed after review: "expired in the ICU" and similar questions are sent back like "died in the ICU" instead of being answered with hospital deaths (scores on every question file unchanged); the optional language model never runs code shipped in a model folder; the real-data runner refuses an output path with a line break, which could get past its cloud-folder check.
- Handoff rehearsal: A ran on Salman's MacBook. All three steps also ran on one cloud machine under three separate accounts ([evidence](course/handoff.md#isolated-three-account-run-on-29-december-2026)). Krish ran B on his laptop from A's file, and the file he sent passes every check that doesn't need A's file. Step C then ran on both real files in a separate cloud account on 31 December, with no training updates and the expected scores ([evidence](course/handoff.md#step-c-on-as-and-bs-real-files-31-december-2026)). The cloud check and Hrutil’s laptop evaluation are recorded separately.

## Step 14 · Held-out evaluation on 31 December 2026

- Hrutil completed the [offline handoff](course/handoff.md#evaluation-on-31-december-2026) on CPU with zero fits. The reconstructed output matched the checksum on the terminal receipt. Independent hashing of the original file remains unconfirmed.
- The [three-model comparison](course/report.md#three-laptop-handoff) separates ranking from probability error. The [main report draft](course/calibration-report.md) draws on the existing E13 synthetic results. The handoff adds no new patient sample to E13.

## Step 15 · Loader fix, containers and gate report on 1 January 2027

- Merged: #88 and #90 (handoff, report draft, team plan, source checks) and #89 (620 tests passed before the last small fix, then CI).
- **eICU loader:** eICU gives only the discharge year, and hospital stay ids need not be in date order. A patient who died could therefore appear to be admitted again, which fails the hospital at the quality gate. A stay that ended in death now goes last in its year, and one admission keeps one date when its ICU rows disagree. The order of the other stays within a year remains unknown, so "first ICU stay" means the first by discharge year. Synthetic stay times are identical before and after.
- **Containers (#8, closed):** CI builds the image and trains four synthetic hospitals with a coordinator, each in its own container, on one machine.
- **Data guard:** CI ran the check on no files. It now checks every tracked file and fails the build.
- **`harmonifl gate-report` (#25):** how many hospitals fail each quality check, with no training and no model results.
- **Proposal:** five claims softened after an AI reference check, which left ten entries unchecked. The team still checks every entry by hand.
- Hrutil has #27, #91, #16 and #17.
