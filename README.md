# HarmoniFL

**Hospitals that can't share patient data train one model together, with privacy a review board can check.**

HarmoniFL is a standards-first, privacy-audited, hierarchical federated learning system for ICU risk prediction. It is a health informatics course project (CS792/HLTH612, University of Waterloo, Winter 2027). ICU mortality on eICU-CRD is the first test case.

> **Status (v0.8):** works end to end on synthetic, eICU-shaped data (no real patients), both as a simulator and as **separate hospital services talking to a coordinator over HTTP**, with per-hospital policy files. It has not run across real machines or real hospitals, and its numbers are not clinical evidence. See [what's real and what isn't](docs/04-architecture.md#whats-real-today-and-what-isnt) and the [issues](https://github.com/salmanbashashaik/HarmoniFL/issues) for the roadmap.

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

Federated training matches pooling; secure aggregation costs nothing in accuracy; DP has a measurable price that the smallest hospitals pay most. Audits: with noise off the one-run auditor finds ε ≥ 0.96; at ε = 1 it finds ε ≥ 0.01. Details and caveats: [docs/10-experiments-and-results.md](docs/10-experiments-and-results.md).

## Quickstart

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate   # or: python3 -m venv .venv
uv pip install -e ".[dev]"     # macOS: PyPI torch is the CPU/MPS build
# Linux without GPU: uv pip install torch --index-url https://download.pytorch.org/whl/cpu first
pytest -q                                   # 44 tests, ~2 min on a laptop
harmonifl demo --out runs/demo              # ~5 min on 2 CPU cores, 1 seed
cat runs/demo/results.md runs/demo/privacy_statement.md   # figures: runs/demo/figures/*.svg
bash scripts/network_demo.sh                # 6 hospital processes + coordinator over HTTP, ~1 min
```

No GPU or cluster is needed.

### Command line

| Command | What it does |
|---|---|
| `harmonifl demo --out DIR [--seeds N]` | Quick end-to-end run on a small synthetic network |
| `harmonifl suite --out DIR [--seeds N] [--no-audits] [--no-faults] [--no-gate]` | All experiments E1–E11 plus audits |
| `harmonifl harmonize-eicu --eicu-dir DIR --out DIR [--min-stays N]` | Real eICU or the open demo → one OMOP database per hospital (**your machine only**) |
| `harmonifl crosssite-check --eicu-dir DIR` | One number: patients with stays at more than one hospital |
| `harmonifl share --run DIR` | Writes `shareable_summary.md`: aggregates only, small cells suppressed |
| `harmonifl figures --run DIR` | Redraws the SVG figures from `results.json` |
| `harmonifl serve --model FILE [--port N]` | Runs the CDS Hooks service for a released model |
| `harmonifl build-synthetic --out DIR [--small]` | Builds a synthetic network (one OMOP database per hospital) |
| `harmonifl policy init --network DIR` / `policy show FILE` | Writes default policy files per hospital / validates one and prints its hash |
| `harmonifl query --network DIR --group-by age_band,sex` | Federated stratified count, answered within each hospital's policy |
| `harmonifl node serve --network DIR --hospital ID --port N [--token T]` | Runs one hospital as an HTTP service |
| `harmonifl coordinate --nodes nodes.json --out DIR [--epsilon E]` | Trains over the network against running nodes |

## What is built

| Layer | Module | What it does | Verified by |
|---|---|---|---|
| Synthetic network | `synth.py`, `network.py` | eICU-schema tables with eICU region proportions (thin Northeast), SI-unit sites, multi-stay patients and 4 injectable faults | `test_generator_is_deterministic…` |
| Vocabulary | `vocab.py`, `mappings/source_to_concept_map.csv` | 18 LOINC measurements, UCUM conversions, Usagi-style map; Athena swap via `Vocabulary.load_athena` | `test_athena_swap`, `test_si_units_are_converted` |
| OMOP CDM 5.4 subset | `omop.py` | One DuckDB file per hospital; unmapped codes kept with concept 0 | `test_node_dbs_hold_only_their_hospital` |
| eICU → OMOP | `adapters/eicu.py` | Anchors eICU minute offsets to timestamps, normalises units, maps labs and vitals | label/ground-truth tests |
| FHIR R4 ↔ OMOP | `adapters/fhir.py` | Renders some hospitals as FHIR (local codes, entered-in-error duplicates); ingests per the HL7 Vulcan rules | `test_fhir_path_equals_eicu_path`, `test_fhir_resources_validate_as_r4` |
| Quality gate | `dq.py` | Conformance, completeness and plausibility checks plus a network reference check | `test_faults_fail_the_gate` |
| Cohort | `cohort.py` | Adults, ICU ≥ 24 h, first stay per patient; first-24 h features; in-hospital death | `test_labels_match_ground_truth` |
| Feasibility counts | `analytics.py` | Laplace counts, cells < 11 suppressed, ledger debit | demo |
| Secure aggregation | `secagg.py` | Pairwise masking (X25519, HKDF, ChaCha20, fixed point mod 2⁶⁴), min-k rule | `test_secagg_sum_is_exact…` |
| Hierarchical FL | `fl.py` | local / central / flat / hier; HierFAVG; thin regions merged or kept; federated normalisation and recalibration; site intercepts | `test_hierarchy…equals_flat` |
| Patient-level DP | `dp.py`, `fl.py` | Opacus DP-SGD per hospital, noise calibrated to target ε, RDP accounting | `test_dp_hits_target_epsilon` |
| Ledger | `ledger.py` | Append-only, hash-chained JSONL; generates the privacy statement | `test_ledger_chain_detects_tampering` |
| Audits | `audit/` | LiRA, one-run canary audit with a no-noise power test, gradient-inversion probe | `test_one_run…`, `test_single_gradient…` |
| Experiments | `experiments.py`, `figures.py`, `cli.py` | E1–E11, seeds, tuning, figures | `harmonifl demo` |
| Decision support | `cds.py` | HL7 CDS Hooks `patient-view` service | `tests/test_cds.py` |
| Sharing | `share.py` | Aggregates-only summary for real runs | `tests/test_share.py` |
| DUA guard | `scripts/check_no_data.py` | Pre-commit hook that blocks data files | `test_guard_blocks_data_files` |
| Policy layer | `policy.py` | Per-hospital policy files, enforcement, refusals, count budget kept in the ledger | `tests/test_policy_query.py` |
| Query layer | `query.py` | Stratified counts at the detail each policy allows, noise, suppression | `test_query_widens_age_bands…` |
| Hospital node service | `node_service.py` | One hospital as an HTTP API; secure aggregation over HTTP; its own ledger | `tests/test_network.py` |
| Networked coordinator | `coordinator.py` | Gate, normalisation, hierarchical rounds and release over HTTP | `test_networked_federation_equals_in_process_simulator` |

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
| — | [Course documents](docs/course/) | Proposal draft and term kit |
| — | [Demo results](docs/results/) | Full results and generated privacy statement |

## Repository layout

```
harmonifl/            the package (adapters/, audit/, mappings/, and one module per layer)
tests/                44 tests (pytest)
scripts/              real-eICU runbook, networked demo, CDS demo client, data guard
docs/                 documentation, figures, course documents, demo results
Dockerfile, docker-compose.yml   node/coordinator containers (written, not yet built)
pyproject.toml        dependencies and the `harmonifl` command
```

## Rules for real data

Never commit data, never send credentialed rows or anything derived from them to an online service or AI assistant, and run credentialed steps only on your own machine. Every team member needs their own PhysioNet credentialing. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [runbook](docs/12-real-eicu-runbook.md).

## AI assistance

Substantial parts of the code, documentation and research summaries were produced with an AI assistant (Claude). See [AI_DISCLOSURE.md](AI_DISCLOSURE.md).
