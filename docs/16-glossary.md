# 16. Glossary

| Term | Meaning |
|---|---|
| **APACHE** | A widely used ICU severity-of-illness score, mostly used to benchmark ICUs |
| **AUROC** | Area under the ROC curve: how well a model ranks patients who died above those who didn't (0.5 = coin flip, 1 = perfect) |
| **AUPRC** | Area under the precision–recall curve: how often the patients a model ranks as high risk actually died, averaged over cut-offs; a model ranking at random scores about the death rate, so it is harsher than AUROC when deaths are rare |
| **Athena** | OHDSI's download site for standard vocabularies (LOINC, SNOMED, …) with concept ids and hierarchies |
| **Brier score** | Mean squared error of predicted probabilities; lower is better |
| **Calibration slope / intercept** | Whether predicted risks match observed rates; slope 1 and intercept 0 are ideal; slope < 1 means predictions are too extreme. The intercept here is fitted with the slope fixed at 1 ("calibration in the large"): below 0, predicted risks are too high on average |
| **CDS Hooks** | HL7 standard for an EHR to call an external decision-support service and show its "cards" in the clinician's workflow |
| **Cohort** | The set of patients included in the dataset |
| **Cross-silo FL** | Federated learning between a few large, reliable organisations (like hospitals), as opposed to millions of phones |
| **DataQualityDashboard (DQD)** | OHDSI tool that runs data-quality checks on an OMOP database |
| **Double masking** | Secure aggregation where each client adds a private self-mask on top of its pairwise masks, so the round can finish without dropped clients and a late vector stays hidden |
| **DP (differential privacy)** | A guarantee that the output barely changes whether or not any one person's data is included; strength set by ε (smaller is stronger) and δ |
| **DP-SGD** | Training with DP: clip each example's gradient and add Gaussian noise |
| **DuckDB** | An embedded database in a single file; one per hospital here |
| **DUA** | Data use agreement; PhysioNet's credentialed DUA governs eICU and MIMIC |
| **ECE (expected calibration error)** | Average gap between predicted risk and observed death rate across bins of predicted risk (here 10 bins with about equal numbers of patients), weighted by each bin's size; 0 is ideal |
| **eICU-CRD** | eICU Collaborative Research Database: about 200,000 ICU stays at 208 US hospitals (2014–2015), on PhysioNet |
| **ε (epsilon), δ (delta)** | DP privacy parameters; here δ = 1e-5 and ε ∈ {1, 3, 8} |
| **FedAvg** | Federated averaging: the server averages hospitals' model updates weighted by data size |
| **Federated analytics / query** | Answering questions (counts, statistics) across sites without moving data |
| **Federated learning (FL)** | Training a shared model where the data lives; only model updates move |
| **FHIR R4** | HL7's standard for exchanging health data as resources (Patient, Encounter, Observation) |
| **Gradient inversion** | Attack that rebuilds training inputs from model updates |
| **HierFAVG** | Hierarchical FedAvg: aggregate within regions often, across regions less often |
| **LiRA** | Likelihood-ratio membership-inference attack (Carlini et al. 2022) |
| **LOINC** | Standard codes for lab tests and clinical measurements |
| **Hospital node** | One hospital running HarmoniFL as its own HTTP service (`harmonifl node serve`) |
| **Coordinator** | The network-side program that runs a study against hospital nodes (`harmonifl coordinate`) |
| **Membership inference** | Attack that guesses whether a person was in the training data |
| **min_k** | Minimum number of hospitals in a secure-aggregation group |
| **Mutual TLS (mTLS)** | TLS where both ends show a certificate signed by a certificate authority (CA) the other trusts; here a hospital node answers only the coordinator's certificate |
| **OMOP CDM** | OHDSI's Observational Medical Outcomes Partnership Common Data Model: a standard set of tables and concepts for health data |
| **One-run audit** | Steinke, Nasr & Jagielski (2023): insert canaries, train once, derive a lower bound on ε |
| **Opacus** | PyTorch library for DP-SGD |
| **PhysioNet** | Repository hosting eICU and MIMIC, with credentialed access |
| **Policy file** | A hospital's own JSON rules: what may leave, how detailed, how much privacy budget |
| **Refusal** | A request a hospital's policy rejects; always logged, never silent |
| **RDP accountant** | Rényi-DP method for tracking total ε over many training steps |
| **Secure aggregation (SecAgg)** | Protocol where the server learns only the sum of clients' updates, not any single one |
| **Shamir secret sharing** | Splitting a secret into n shares so that any t of them rebuild it and fewer reveal nothing |
| **Site intercept** | A per-hospital baseline-risk term fitted and kept at that hospital |
| **Small-cell suppression** | Not releasing counts below a threshold (11 here) |
| **Thin region** | A region with fewer hospitals than `min_k` |
| **UCUM** | Unified Code for Units of Measure (e.g. `mg/dL`, `Cel`, `mm[Hg]`) |
| **Unit of privacy** | Whose participation DP hides: a record (one ICU stay) or a patient |
| **Usagi** | OHDSI tool for mapping local codes to standard concepts |
| **Vulcan FHIR-to-OMOP IG** | HL7 implementation guide for converting FHIR to OMOP |
