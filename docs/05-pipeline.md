# 5. The pipeline, step by step

```mermaid
flowchart TB
  subgraph IN["Inside each hospital (patient rows never leave)"]
    A["1. Ingest<br/>eICU tables or FHIR R4"] --> B["2. Harmonise<br/>OMOP, LOINC, UCUM"]
    B --> C["3. Quality check<br/>pass/fail + check values leave"]
    C --> D["4. Build dataset<br/>first 24 h of ICU stay"]
    D --> E["5. Train locally<br/>DP-SGD"]
  end
  F0["0. Feasibility counts<br/>noisy, small cells hidden"]
  E --> F["6. Region<br/>secure aggregation"]
  F --> G["7. Nation<br/>combine regions, repeat rounds"]
  G --> H["8. Release<br/>recalibrate, site intercepts, ledger, audits"]
  H --> I["9. Bedside<br/>CDS Hooks risk card"]
  B -.-> F0
```

## 0. Feasibility counts (before any training)

The study team first asks how many eligible patients each hospital has. Each hospital answers with a count plus discrete Laplace noise (`analytics.dp_count`), and counts below 11 are suppressed. Every query is recorded in the ledger and spends privacy budget. Code: `harmonifl/analytics.py`.

## 1. Ingest

Each hospital reads its own source data in its native shape:

- **eICU-CRD tables** (`hospital`, `patient`, `lab`, `vitalPeriodic`, `vitalAperiodic`), or
- **HL7 FHIR R4 NDJSON** (Patient, Encounter, Observation), as an EHR's bulk export would produce.

In the synthetic network some hospitals are deliberately rendered as FHIR, one with local lab codes and some "entered-in-error" observations, so the federation has real format differences while ground truth is kept. Code: `harmonifl/adapters/`.

## 2. Harmonise

Both paths produce the same OMOP CDM 5.4 tables in a DuckDB file per hospital, with LOINC concepts and UCUM units. The FHIR path and the eICU path produce identical results for the same patients (`test_fhir_path_equals_eicu_path`). Details: [Harmonisation](06-harmonisation.md).

## 3. Quality check

About a dozen checks run inside the hospital: codes mapped, units correct, measurements present, values plausible, no label leakage, and one comparison against network-wide rates. A hospital that fails a critical check sits out of training. Only check names, pass/fail flags and the check values leave. Details: [Data-quality gate](07-data-quality-gate.md).

## 4. Build the dataset

One query, run identically at every hospital: adults, ICU stay of at least 24 hours, discharge location recorded, first ICU stay only. Each row holds 74 numbers (age, sex, mean/min/max of 18 measurements over the first 24 hours, and 18 missing flags) and a label (died during that hospital admission). Details: [Cohort and features](08-cohort-and-features.md).

## 5. Train locally with privacy

Each hospital splits its patients 60/20/20 into training, validation and test. Features are scaled with network-wide statistics computed under secure aggregation. The hospital then trains a few local steps with Opacus DP-SGD: each patient's gradient is clipped and Gaussian noise is added, calibrated so the whole run meets a target ε at δ = 1e-5. Details: [Privacy](09-privacy.md).

## 6. Region

Each hospital masks its model update with pairwise masks agreed with the other hospitals in its region. The regional aggregator adds the masked updates; the masks cancel, so it learns only the region's weighted sum, never one hospital's update. Groups smaller than `min_k` are merged or flagged.

## 7. Nation

The national coordinator combines the regional sums into a new model (FedAvg weighted by patient count) and sends it back. This repeats for 20–30 national rounds (the demo uses 20). The round with the best federated validation loss is kept.

## 8. Release

- **Recalibration:** the intercept is re-fitted on validation data, using secure-aggregated sums (`fl.federated_recalibrate`).
- **Site intercepts (E10/E11):** each hospital fits its own baseline-risk intercept on its validation data and keeps it on site (`fl.local_intercepts`).
- **Ledger:** the release is written to the hash-chained ledger with ε, δ, accountant, unit of privacy and number of private runs.
- **Audits:** LiRA membership inference, a one-run canary audit and a gradient-inversion probe test the protection.

## 9. Bedside

The released model is served by an HL7 CDS Hooks service. When a clinician opens a patient's chart, the EHR sends the patient, encounter and observations; the service builds the same features and returns a card with the risk, the inputs used and the model's privacy provenance. Details: [CDS Hooks](11-cds-hooks.md).

## What crosses a hospital's walls

| Leaves the hospital | Protection |
|---|---|
| Quality-check results (pass/fail plus check values) | Aggregates only; raw counts only as pass/fail |
| Feasibility counts | Discrete Laplace noise, counts under 11 suppressed |
| Sums for normalisation and the network death-share reference | Secure aggregation |
| Masked model updates | Secure aggregation + DP-SGD |
| One-time public keys and Shamir shares of the hospital's mask key and self-mask seed | Shares are encrypted to the hospital that holds them; revealed only to remove masks at the end of a round, never both secrets of one hospital ([docs/09](09-privacy.md#dropped-hospitals-double-masking)) |
| The final model | DP-SGD, audited |

Patient rows never leave.
