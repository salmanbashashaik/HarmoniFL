# 3. Design rationale

This summarises the second deep dive (December 2026), which turned the background research into a design for a 2–3 person, full-term health informatics project. The team's scoping answers were: full term (12+ weeks); data access "depends on how easy it is to get"; emphasis on privacy/ML engineering and health data standards.

## Why this concept won

Five candidate projects were scored out of 25 on feasibility, data availability, novelty, demo-ability and health informatics learning outcomes.

| # | Concept | Score | Fate |
|---|---|---|---|
| 1 | **HarmoniFL**: heterogeneous formats → OMOP → quality gate → DP federated analytics → hierarchical FL (per-tier secure aggregation + patient-level DP) → attack audits + ledger | **22** | Chosen |
| 2 | OMOP federated feasibility network (DP cohort counts, no training) | 21 | Safest but duplicates OHDSI/Vantage6; became HarmoniFL's federated-analytics module |
| 3 | Hierarchical ECG FL on PhysioNet/CinC 2021 | 17 | Thin standards story, most sources lack patient IDs; kept as fallback data |
| 4 | DP synthetic data vs FL head-to-head | 17 | Real gap but research-grade for time series; optional sandbox |
| 5 | Cross-site patient-level DP accounting | 13 | Most novel but depends on an unverified data property; conditional experiment |

HarmoniFL was the only concept where both chosen emphases (privacy/ML and standards) carry weight, rather than one being decoration.

## Why eICU-CRD

- eICU-CRD v2.0 covers about 200,000 ICU stays at 208 US hospitals (2014–2015). Each hospital has a `region` (Midwest, Northeast, South, West), teaching status and bed-size category, so the hierarchy is real.
- The Northeast has few hospitals, which naturally creates the "thin region" case (E9).
- Open fixtures for building the pipeline before credentialed access: the eICU demo (ODbL), the MIMIC-IV demo (raw, FHIR and OMOP versions), and Synthea.
- Access is individual: each team member needs CITI training, their own PhysioNet credentialing and a signed DUA. Sharing data within a team or class is not permitted, and credentialed rows must never be sent to online AI services.

## Key design decisions

| Decision | Why |
|---|---|
| OMOP CDM 5.4 as the analytic target, FHIR R4 as an ingest format | OMOP has fixed tables, standard concepts and OHDSI data-quality tooling; FHIR is how hospitals actually exchange data. The interesting failures happen at the FHIR → OMOP seam. FHIR → OMOP follows the HL7 Vulcan FHIR-to-OMOP implementation guide. |
| One DuckDB file per hospital | Laptop-scale, no server, and it makes "data stays at the hospital" concrete in code. |
| Data-quality gate inside each node, before aggregation | Once updates are securely aggregated, the coordinator can't inspect a site, so faults must be caught at the node. |
| First ICU stay per patient | One example per patient means per-example DP-SGD is patient-level DP by construction (Opacus clips per example, not per patient). |
| Own pairwise-masking secure aggregation | Frameworks configure secure aggregation globally, not per tier; a few hundred lines of our own code give per-region protection and are themselves a teaching artifact. |
| In-process simulator instead of Flower | The per-tier logic would be custom in Flower anyway; wrapping the local trainer in a Flower client is a stretch goal. |
| Audits as acceptance tests | DP implementation bugs are common and hard to see; a no-noise run must make the auditor fail loudly. |
| Privacy ledger | Every count query, tuning run and model release is recorded with ε, δ, accountant and unit of privacy; the privacy statement is generated from it. |
| Simple models (logistic regression, small MLP) | DP is cheaper on small models, CPU is enough, and the point is the system, not the architecture. |

## Leakage rule

Do not use discharge-coded diagnoses as predictors (they inflated AUROC by 0.038 in Tertulino et al., 2026). Features come only from the first 24 hours of the ICU stay, and the quality gate checks that no cohort patient died inside that window.

## Threat model

- **Assets:** patient rows, per-hospital updates, per-hospital statistics, the released model.
- **Adversaries:**
  1. An honest-but-curious regional aggregator: mitigated by secure aggregation plus local DP.
  2. An honest-but-curious national coordinator: sees only regional sums and noisy counts.
  3. An outside user of the released model running membership inference: mitigated by DP, tested with LiRA and a one-run audit.
  4. A regional aggregator colluding with all but one hospital in a thin region: secure aggregation no longer helps, only local DP does (E9).
  5. An outside attacker on the network between hospital nodes and the coordinator: mitigated by mutual TLS in the networked mode, where a node answers only the coordinator's certificate ([docs/17](17-networked-federation.md#authentication-mutual-tls)).
- **Out of scope:** malicious or poisoning hospitals, side channels, trusted hardware, a stolen coordinator or node private key.

## Experiment plan (as designed)

| ID | Setting | Purpose |
|---|---|---|
| E1 | Local only | Lower bound; small-site pain |
| E2 | Centralised (pooled) | Upper bound |
| E3 | Flat FedAvg | FL baseline |
| E4 | Hierarchical FedAvg | Cost of the hierarchy |
| E5 | E4 + per-tier secure aggregation | Must equal E4 |
| E6 | Record-level DP on all stays | Multi-stay patients weaken the guarantee |
| E7 | Patient-level DP, ε ∈ {1, 3, 8} | Main privacy–utility curve |
| E8 | Faulty sites ± quality gate | Harmonisation errors vs DP noise |
| E9 | Thin regions: merge vs keep | Collusion margin vs utility |
| E10–E11 (as built) | E5 / E7 plus each hospital's own intercept | Calibration across hospitals |
| Stretch | DP synthetic data arm; MIMIC-IV as an extra FHIR node; cross-site composition | See [next steps](14-meetings-and-next-steps.md) |

Protocol hygiene borrowed from Tertulino et al. (2026): patient-level splits inside each hospital, tuning on validation data for every arm, best-validation-round selection with the same rule everywhere, no client-level SMOTE, recalibration on validation data, at least 5 seeds.

## Related work and what HarmoniFL adds

| Work | What it did | What it lacks |
|---|---|---|
| Pfohl, Dai & Heller (2019) | FedAvg ± DP-SGD across 31 eICU hospitals | No hierarchy, no secure aggregation, no standards layer, record-level DP, no audits |
| Tertulino et al. (2026) | Seven aggregation strategies on 49 eICU hospitals | No privacy mechanisms, no harmonisation layer |
| Kerkouche et al. (2021) | FL with record-level DP-SGD (ε = 1, 2, 4) and compressed updates across 314 Premier hospitals | No calibration reported |
| FedSelect-ME (Vatani & Ebrahimi Atani, 2025) | Hierarchical FL on eICU with five regional edges, homomorphic-encryption secure aggregation and noise at the edges | No ε or δ reported, no calibration |
| FeederNet (Lee et al., 2023) | FL on a Korean OMOP network | No DP or audits |
| Mateus et al. (2024) | OMOP + FL for nine Dutch dementia cohorts | Flat, no DP audits |
| EHRFL (2024) | FL across EHR schemas via text | Bypasses standards |

Hierarchical FL with secure aggregation and DP on eICU's regions has been done (FedSelect-ME), so it is not claimed as new. What HarmoniFL adds, to our knowledge: the per-hospital calibration cost of patient-level DP and what each hospital can repair on site ([docs/21](21-calibration-study.md)); a quality gate placed before secure aggregation; patient-level DP by construction with a record-vs-patient comparison; audits as acceptance tests with a ledger-generated privacy statement; and a measured comparison of harmonisation errors against DP noise.

## Key references

- Pollard et al. (2018). The eICU Collaborative Research Database. Scientific Data. https://www.nature.com/articles/sdata2018178
- Pfohl, Dai & Heller (2019). Federated and differentially private learning for EHRs. https://arxiv.org/pdf/1911.05861
- Tertulino et al. (2026). https://arxiv.org/pdf/2610.17265
- Kerkouche et al. (2021). Privacy-preserving and bandwidth-efficient federated learning: an application to in-hospital mortality prediction. CHIL 2021. https://doi.org/10.1145/3450439.3451859
- Vatani & Ebrahimi Atani (2025). FedSelect-ME: a secure multi-edge federated learning framework with adaptive client scoring. https://arxiv.org/abs/2511.01898
- HL7 FHIR-to-OMOP (Vulcan) implementation guide. https://hl7.org/fhir/uv/omop/INFORMATIVE1/en/
- PhysioNet FAQ on credentialed access. https://physionet.org/about/faqs/
- Opacus. https://github.com/meta-pytorch/opacus
- FLamby benchmark. https://github.com/owkin/FLamby
