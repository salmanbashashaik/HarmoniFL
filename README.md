# HarmoniFL

**Hospitals that can't share patient data train one model together, with privacy a review board can check.**

HarmoniFL is a standards-first, privacy-audited, hierarchical federated learning system for ICU risk prediction. It is a health informatics course project (CS792/HLTH612, University of Waterloo, Winter 2027). ICU mortality on eICU-CRD is the first test case.

> **Status (v0.8):** works end to end on synthetic, eICU-shaped data (no real patients), both as a simulator and as **separate hospital services talking to a coordinator over HTTP**, with per-hospital policy files. The HTTP services have run on one machine. The team also completed an offline handoff across three laptops. All results are synthetic and have no clinical validation. See [what's real and what isn't](docs/04-architecture.md#whats-real-today-and-what-isnt) and the [issues](https://github.com/salmanbashashaik/HarmoniFL/issues) for the roadmap.

## The questions we study

**Main question:** what does patient-level privacy cost each hospital in calibration and ranking, and can it be prevented or repaired? See the [main study report](docs/course/calibration-report.md) and [protocol](docs/21-calibration-study.md). A [live demo](https://salmanbashashaik.github.io/harmonifl/) runs trained models in the browser on synthetic patients.

**Second study:** does hospital order matter? Reversing the order changed AUROC by 0.023 on average in 75 paired synthetic comparisons. See the [technical report](docs/course/report.md), [reproduction commands](docs/course/runbook.md), [slides](docs/course/HarmoniFL.pdf) and [issue index](docs/course/status.md).

For the [three-laptop rehearsal](docs/course/handoff.md), one site trains a synthetic model, a second continues from its weights and a third assesses the frozen models. On 31 December 2026 the third laptop scored all three checkpoints with zero training updates. See the [three-model comparison](docs/course/report.md#three-laptop-handoff).

## Why

- One hospital rarely has enough patients to train a good model; on our synthetic network, hospitals training alone averaged 0.65 AUROC and the worst scored 0.49 (a coin flip).
- Pooling data is slow or impossible under privacy law (PHIPA, HIPAA, GDPR).
- Federated learning rarely leaves the lab, because hospitals record data differently, FL alone isn't private, and privacy claims are rarely checkable.

HarmoniFL answers each of those objections:

| Objection | Answer |
|---|---|
| "Our codes and units differ" | Each hospital converts eICU tables or FHIR R4 to **OMOP CDM 5.4** with LOINC and UCUM |
| "Is their data any good?" | A **data-quality gate** runs inside each hospital before it may join |
| "Could someone rebuild our patients?" | **Patient-level DP-SGD**, **per-tier secure aggregation**, and **attacks we run against ourselves** |
| "Show us what was released" | A **hash-chained privacy ledger** and a generated privacy statement |
| "Who would use it?" | An **HL7 CDS Hooks** risk card inside the EHR |
| "We set our own rules" | A **policy file per hospital**, enforced on every request, with refusals logged |

## How it works

```mermaid
flowchart LR
  subgraph HOSP["Each hospital (rows never leave)"]
    A[eICU / FHIR] --> B[OMOP + LOINC + UCUM] --> C[Quality gate] --> D[First-24 h features] --> E[DP-SGD]
  end
  E -->|masked update| R[Region: secure aggregation]
  R -->|regional sum| N[Nation: combine, repeat rounds]
  N --> L[Release: recalibrate, ledger, audits]
  L --> K[CDS Hooks risk card]
```

Full walkthrough: [docs/05-pipeline.md](docs/05-pipeline.md).

## Headline results (synthetic, 3 seeds)

| Arm | AUROC | Worst-hospital AUROC |
|---|---|---|
| E1 each hospital alone | 0.646 ± 0.005 | 0.487 |
| E2 all data pooled | 0.735 ± 0.012 | 0.611 |
| E3 flat federated | 0.742 ± 0.004 | 0.621 |
| E5 hierarchical + secure aggregation | 0.729 ± 0.004 | 0.601 |
| E7 patient-level DP, ε = 3 | 0.698 ± 0.004 | 0.555 |
| E7 patient-level DP, ε = 8 | 0.714 ± 0.018 | 0.602 |

Federated training matches pooling; secure aggregation costs nothing in accuracy; DP has a measurable price that the smallest hospitals pay most. Audits: with noise off the one-run auditor finds ε ≥ 1.63; at ε = 1 it finds ε ≥ 0. Details and caveats: [docs/10-experiments-and-results.md](docs/10-experiments-and-results.md).

## Quickstart

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate   # or: python3 -m venv .venv
uv pip install -e ".[dev]"     # macOS: PyPI torch is the CPU/MPS build
# Linux without GPU: uv pip install torch --index-url https://download.pytorch.org/whl/cpu first
pytest -q                                   # 124 tests, ~3 min on a laptop
harmonifl demo --out runs/demo              # ~5 min on 2 CPU cores, 1 seed
cat runs/demo/results.md runs/demo/privacy_statement.md   # figures: runs/demo/figures/*.svg
bash scripts/network_demo.sh                # 6 hospital processes + coordinator over mutual TLS, ~1 min
```

No GPU or cluster is needed. New to the project? [docs/20](docs/20-tutorial.md) walks through all of this step by step.

### Command line

| Command | What it does |
|---|---|
| `harmonifl demo --out DIR [--seeds N]` | Quick end-to-end run on a small synthetic network |
| `harmonifl suite --out DIR [--seeds N] [--no-audits] [--no-faults] [--no-gate] [--no-synthetic]` | All experiments E1–E12 plus audits |
| `harmonifl calibration --out DIR [--seeds N]` | E13, the core study: what patient-level DP costs each hospital, and what on-site recalibration repairs ([docs/21](docs/21-calibration-study.md)) |
| `harmonifl harmonize-eicu --eicu-dir DIR --out DIR [--min-stays N]` | Real eICU or the open demo → one OMOP database per hospital (**your machine only**) |
| `harmonifl preflight-eicu --eicu-dir DIR --out DIR` | Before `harmonize-eicu`: every column it reads, free disk space, memory (no data values shown) |
| `harmonifl crosssite-check --eicu-dir DIR` | One number: patients with stays at more than one hospital |
| `harmonifl share --run DIR` | Writes `shareable_summary.md`: aggregates only, small cells suppressed, E13's hospital averages if it ran |
| `harmonifl figures --run DIR` | Redraws the SVG figures from `results.json` |
| `harmonifl serve --model FILE [--port N]` | Runs the CDS Hooks service for a released model |
| `harmonifl build-synthetic --out DIR [--small]` | Builds a synthetic network (one OMOP database per hospital) |
| `harmonifl policy init --network DIR` / `policy show FILE` | Writes default policy files per hospital / validates one and prints its hash |
| `harmonifl query --network DIR --group-by age_band,sex` | Federated stratified count, answered within each hospital's policy |
| `harmonifl pki init --network DIR --out DIR [--hosts H,...] [--requests DIR]` | Certificates for mutual TLS: a local CA, one per hospital node, one for the coordinator; with `--requests` it signs keys the hospitals made themselves |
| `harmonifl pki request (--hospital ID \| --coordinator) --out DIR` | Makes your own key, which stays in DIR, and a signing request for `pki init` |
| `harmonifl node serve --network DIR --hospital ID --port N [--token T] [--tls-cert C --tls-key K --tls-ca CA]` | Runs one hospital as an HTTP service; with the TLS flags it answers only the coordinator's certificate |
| `harmonifl coordinate --nodes nodes.json --out DIR [--epsilon E]` | Trains over the network against running nodes |

## What is built

| Layer | Module | What it does | Verified by |
|---|---|---|---|
| Synthetic network | `synth.py`, `network.py` | eICU-schema tables with eICU region proportions (thin Northeast), SI-unit sites, multi-stay patients and 4 injectable faults | `test_generator_is_deterministic…` |
| Vocabulary | `vocab.py`, `mappings/source_to_concept_map.csv` | 18 LOINC measurements, UCUM conversions, Usagi-style map, OMB race and ethnicity categories; Athena swap via `Vocabulary.load_athena` | `test_athena_swap`, `test_si_units_are_converted` |
| OMOP CDM 5.4 subset | `omop.py` | One DuckDB file per hospital; unmapped codes kept with concept 0 | `test_node_dbs_hold_only_their_hospital` |
| eICU → OMOP | `adapters/eicu.py` | Anchors eICU minute offsets to timestamps, normalises units, maps labs and vitals, race and ethnicity | label/ground-truth tests, `test_race_and_ethnicity_reach_omop…` |
| FHIR R4 ↔ OMOP | `adapters/fhir.py` | Renders some hospitals as FHIR (local codes, entered-in-error duplicates, US Core race and ethnicity); ingests per the HL7 Vulcan rules | `test_fhir_path_equals_eicu_path`, `test_fhir_resources_validate_as_r4`, `test_fhir_race_and_ethnicity_follow…` |
| Quality gate | `dq.py` | Conformance, completeness and plausibility checks plus a network reference check | `test_faults_fail_the_gate` |
| Cohort | `cohort.py` | Adults, ICU ≥ 24 h, first stay per patient; first-24 h features; in-hospital death | `test_labels_match_ground_truth` |
| Feasibility counts | `analytics.py` | Discrete Laplace counts (exact integer sampler, fresh operating-system randomness), cells < 11 suppressed, ledger debit | `test_discrete_laplace_draws_exactly…`, `test_feasibility_noise_is_fresh…` |
| Secure aggregation | `secagg.py` | Pairwise masking (X25519, HKDF, ChaCha20, fixed point mod 2⁶⁴), min-k rule; double masking with Shamir shares survives dropped hospitals (in process and over HTTP) | `test_secagg_sum_is_exact…`, `test_secagg_recovers_exact_sum_after_dropouts`, `test_secagg_random_…` |
| Hierarchical FL | `fl.py` | local / central / flat / hier; HierFAVG; thin regions merged or kept; federated normalisation and recalibration; site intercepts | `test_hierarchy…equals_flat` |
| Patient-level DP | `dp.py`, `fl.py` | Opacus DP-SGD per hospital, noise calibrated to target ε, RDP accounting; a hospital node draws its Poisson sampling and noise from the operating system's cryptographic generator, hardened as Opacus' `secure_mode` is, not from torch's generator or a seed | `test_dp_hits_target_epsilon`, `test_node_dp_randomness_comes_only…`, `test_os_poisson_loader…`, `test_os_gaussian…` |
| Ledger | `ledger.py` | Append-only, hash-chained JSONL; generates the privacy statement | `test_ledger_chain_detects_tampering` |
| Audits | `audit/` | LiRA, one-run canary audit with a no-noise power test, a white-box one-run audit with gradient canaries that catches a node adding a quarter of its claimed noise, gradient-inversion probe | `test_one_run…`, `test_white_box_audit_catches…`, `test_single_gradient…` |
| Experiments | `experiments.py`, `figures.py`, `cli.py` | E1–E11, seeds, tuning, figures | `harmonifl demo` |
| Decision support | `cds.py` | HL7 CDS Hooks `patient-view` service | `tests/test_cds.py` |
| Sharing | `share.py` | Aggregates-only summary for real runs | `tests/test_share.py` |
| DUA guard | `scripts/check_no_data.py` | Pre-commit hook that blocks data files | `test_guard_blocks_data_files`, `test_guard_works_as_the_documented…` |
| Policy layer | `policy.py` | Per-hospital policy files, enforcement, refusals, count budget kept in the ledger | `tests/test_policy_query.py` |
| Query layer | `query.py` | Stratified counts at the detail each policy allows, fresh noise, suppression | `test_query_widens_age_bands…`, `test_query_noise_is_fresh…` |
| Count preview | `intent.py`, `reworder.py` | Reads a researcher's question with fixed rules and proposes the least detailed count that answers it; asks when any word is unknown. Optionally, a language model on the same computer rewords the question first | `tests/test_count_reader.py`, `tests/test_reworder.py` |
| Hospital node service | `node_service.py` | One hospital as an HTTP API; secure aggregation over HTTP that survives a node dying mid-round; its own ledger | `tests/test_network.py` |
| Networked coordinator | `coordinator.py` | Gate, normalisation, hierarchical rounds and release over HTTP; carries on without a node that stops answering | `test_networked_federation_equals_in_process_simulator`, `test_networked_study_carries_on…` |
| Mutual TLS | `pki.py` | A local CA; a server certificate per hospital node and a client certificate for the coordinator, so a node answers only the coordinator, and the coordinator accepts each node only as the hospital its certificate names; each hospital can keep its own key and send a signing request | `test_nodes_over_mutual_tls_answer_only_the_coordinator`, `test_coordinator_accepts_a_node_only_as…`, `test_each_hospital_can_keep_its_own_key…` |
| DP synthetic data (E12) | `dpsynth.py` | One (ε, δ)-DP synthetic release per hospital (analytic Gaussian; class-conditional marginals, or pairwise marginals on a fixed public tree); synthetic vs federated vs central | `tests/test_dpsynth.py` |

## Documentation

| # | Doc | What's in it |
|---|---|---|
| 1 | [Vision and problem](docs/01-vision-and-problem.md) | Why this exists, research question, honest framing |
| 2 | [Background research](docs/02-background-research.md) | FL, DP, secure aggregation, synthetic data, attacks, regulation |
| 3 | [Design rationale](docs/03-design-rationale.md) | Why HarmoniFL and eICU, key decisions, threat model, related work |
| 4 | [Architecture](docs/04-architecture.md) | Who runs what, who uses what, what's real vs simulated |
| 5 | [Pipeline](docs/05-pipeline.md) | Every step from ingest to bedside, and what crosses a hospital's walls |
| 6 | [Harmonisation](docs/06-harmonisation.md) | OMOP, LOINC, UCUM, eICU and FHIR adapters |
| 7 | [Data-quality gate](docs/07-data-quality-gate.md) | Every check, thresholds, evidence, gaps |
| 8 | [Cohort and features](docs/08-cohort-and-features.md) | Who is included, the 74 features, splits, normalisation |
| 9 | [Privacy](docs/09-privacy.md) | Secure aggregation, DP, ledger, audits |
| 10 | [Experiments and results](docs/10-experiments-and-results.md) | E1–E11, figures, interpretation |
| 11 | [CDS Hooks](docs/11-cds-hooks.md) | The bedside risk card |
| 12 | [Real eICU runbook](docs/12-real-eicu-runbook.md) | Credentialed data on your own machine |
| 13 | [Known gaps](docs/13-known-gaps.md) | Everything we know is missing or weak |
| 14 | [Meetings and next steps](docs/14-meetings-and-next-steps.md) | Team topics, pitch, notes from Helen, plan |
| 15 | [Project log](docs/15-project-log.md) | How the project was built, step by step |
| 16 | [Glossary](docs/16-glossary.md) | Terms |
| 17 | [Networked federation](docs/17-networked-federation.md) | Hospitals as separate services, node API, secure aggregation over HTTP |
| 18 | [Policy and query layers](docs/18-policy-and-query.md) | Per-hospital rules, refusals, policy-aware counts |
| 19 | [Synthetic vs federated vs central](docs/19-synthetic-vs-federated.md) | E12: DP synthetic data compared with federated learning at equal ε |
| 20 | [Tutorial](docs/20-tutorial.md) | A new teammate's first hour: install, tests, both demos, policies, a query, the ledger |
| 21 | [Core study: the per-hospital cost of privacy](docs/21-calibration-study.md) | E13: what DP costs in calibration and ranking, and what a hospital can repair on site |
| 22 | [How it works](docs/22-how-it-works.md) | A study guide to the code in pipeline order: what each part does, why, what to read, a tiny example, what it doesn't protect (harmonisation, the quality gate, the cohort, federated learning, secure aggregation, differential privacy, the audits, the ledger and the risk card) |
| — | [Course documents](docs/course/) | Proposal draft and term kit |
| — | [Demo results](docs/results/) | Full results and generated privacy statement |

## Repository layout

```
harmonifl/            the package (adapters/, audit/, mappings/, and one module per layer)
tests/                124 tests (pytest)
scripts/              real-eICU runbook, networked demo, CDS demo client, data guard
docs/                 documentation, figures, course documents, demo results
Dockerfile, docker-compose.yml   node/coordinator containers (CI builds and runs them on synthetic data)
pyproject.toml        dependencies and the `harmonifl` command
```

## Rules for real data

Never commit data, never send credentialed rows or anything derived from them to an online service or AI assistant, and run credentialed steps only on your own machine. Every team member needs their own PhysioNet credentialing. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [runbook](docs/12-real-eicu-runbook.md).

## AI assistance

Substantial parts of the code, documentation and research summaries were produced with an AI assistant (Claude). See [AI_DISCLOSURE.md](AI_DISCLOSURE.md).
