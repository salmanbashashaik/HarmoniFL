# HarmoniFL: what patient privacy costs each hospital in a shared ICU risk model

Dec 25, 2026 (first draft Dec 9) · Shaik Salman Basha · Krish Patel · Hrutil Patel

Draft of Assignment 2 (group proposal), CS792/HLTH612, Winter 2027. Written with substantial help from an AI assistant ([disclosure](#ai-use-disclosure)). **Every result here comes from synthetic data. Nothing has been run on real eICU data yet.**

## Summary

**Problem.** Hospitals could build a better ICU risk model together than alone, but patient records can't leave a hospital. Federated learning trains one model while the records stay put. Differential privacy (DP) then limits what the model can reveal about any one patient, but it can distort the risks the model predicts. A score that says 5% when the risk is 20% misleads a clinician, even if it ranks patients well.

**Question.** Across real ICU hospitals, what does patient-level differential privacy cost in calibration and in ranking, who pays, and how much can each hospital repair on site?

- *Calibration*: does a predicted 20% risk mean that about 20% of such patients die?
- *Ranking* (AUROC): do patients who die get higher risks than patients who survive?

**What we will do.** Train the same model with and without DP across the hospitals of eICU, a research database of US intensive-care stays. Measure the cost hospital by hospital. Test two remedies: each hospital corrects the model on its own patients, or training uses a setting that avoids the damage. Six hypotheses are written down before the real-data run.

**What we already have.** A working prototype, and results on synthetic hospitals:

- At our original training setting (clip norm 1), the private model badly understates risk.
- A simple on-site correction is not dependable. On the same simulated hospitals it closed anywhere from almost none to about 90% of the gap, depending on how long the model trained.
- Raising the clip norm from 1 to 5 prevents most of the damage, at a similar cost in ranking. At ε = 3 (a medium privacy level here), the raw log-loss cost falls from +0.068 to +0.003 for larger hospitals and from +0.034 to +0.012 for small ones.

**What is missing.** The real-data run, which is the main result; PhysioNet credentials for every team member; the team's agreement on the hypotheses; a hand check of every reference; and the instructors' answer on ethics review.

## Problem and significance

Privacy law (Ontario's PHIPA, HIPAA, GDPR), institutional risk and data-sharing agreements make it hard to move raw records out of a hospital. Federated learning avoids moving them, yet of 612 healthcare studies in a 2024 systematic review, only 5.2% (32) had a real-life application (Teo et al., 2024). Three problems matter here:

- **Federated learning alone is not private.** Model updates can reveal patient records (Hatamizadeh et al., 2023), and a released model can reveal who was in its training data (Carlini et al., 2022). DP training (DP-SGD; Abadi et al., 2016) limits both by clipping each training record's influence and adding noise. Here each patient is one record.
- **The cost to calibration is rarely reported.** DP-SGD miscalibrates models, and clipping is a major cause (Zhang et al., 2022). Of the federated DP studies on hospital data that we checked, one reports pooled calibration (Nehzati, 2026), and none reports it per hospital or compares it with and without DP.
- **Hospitals record the same thing differently.** Lab names and units vary, and some sites miss deaths outside the ICU. These errors must be caught inside each hospital, because secure aggregation hides individual updates.

This study would tell a hospital network what a stated privacy guarantee costs each member, and what each can do about it.

## Closest work and what we add

The AI assistant checked these against the papers in December 2026, except two: for Bu et al. and Maddock et al. it has read only the abstract. For Nehzati it read the text but not the figures.

| Work | Setting | Privacy | Calibration |
| --- | --- | --- | --- |
| Pfohl et al. 2019 | 31 eICU hospitals | DP; the unit is one record | Not reported |
| Kerkouche et al. 2021 | 314 Premier hospitals | DP; the unit is one record; ε = 1, 2, 4 | Not reported |
| Vatani and Ebrahimi Atani 2025 (preprint) | eICU hospitals in five groups, one of unknown region | Homomorphic encryption and DP noise; no ε or δ reported | Not reported |
| Tertulino et al. 2026 (preprint) | 49 eICU hospitals | None | Before and after one shared recalibration |
| Zhang et al. 2022 | Not federated, not clinical | DP | Shows the damage, and that DP versions of recalibration reduce it |
| Bu et al. 2023 | Not federated, not clinical | DP | A larger clip norm gives much better calibration at the same privacy |
| Nehzati 2026 | 47 US institutions, readmission | DP; ε = 1; the unit is not stated | Pooled Brier and ECE only; not per site, not with against without DP |
| Maddock et al. 2025 (preprint) | Federated, not on hospital data | User-level DP | Federated calibration methods |

Each of these pieces has been done before, and we do not claim to be first. That clipping harms calibration, and that a larger clip norm or recalibration helps, is already known. We found no eICU study that compares each hospital's calibration with and without patient-level DP, but our search was not exhaustive. We add:

- the cost per hospital, in calibration and ranking separately, with ε, δ and the unit of privacy stated;
- a comparison of repairing the damage on site with preventing it in training;
- hypotheses fixed before the real-data run.

## Aims

1. **Measure the cost of patient-level privacy and test both remedies (experiment E13).**
2. **Put every hospital's data in one standard form,** and check its quality before the hospital may join.
3. **Train across hospitals with privacy that can be checked:** secure aggregation, DP, attacks on our own model, and a tamper-evident log.
4. **Show the score in the clinician's workflow** as a risk card (HL7 CDS Hooks).

## Core study (E13)

**Models compared.** Each hospital alone; federated without DP; federated with DP at ε = 8, 3 and 1 (smaller means more private); and clipping without noise. The last is a control, not a private model. All clipped models are trained at clip norms 1 and 5. The clip norm caps how much one patient can move the model.

**Repairs compared.** Each model is scored raw; with one shared intercept; with each hospital's own intercept (one number that shifts all its risks up or down); and with its own intercept and slope. A hospital's own corrections are fitted on its validation patients and never leave it. They can repair calibration but can't change that hospital's AUROC, because they keep its patients in the same order.

**Measures.** The main one is log loss per hospital, which penalises wrong probabilities; "cost" means the difference from the federated model without DP. We also report AUROC within each hospital, calibration in the large (0 is ideal; above 0 means predicted risks are too low) and calibration slope.

**Fair comparison.** Five seeds. Training stops at a fixed round. Learning rates and clip norms are chosen on synthetic data only, which costs no privacy. "Small" hospitals are the quarter with the fewest training patients, fixed before looking at results. Intervals resample hospitals after averaging seeds.

### Hypotheses

These come from synthetic results, so only real data can test them. The team agrees on them before the run and does not edit them afterwards. Hypotheses 1 to 5 are tested at clip norm 1. Hypothesis 6 was added on December 25, 2026, before any real-data run ([full protocol](../21-calibration-study.md)).

1. **Direction:** the raw model at ε = 3 predicts risks that are too low (pooled calibration-in-the-large above 0).
2. **Cause:** clipping only accounts for at least 80% of the raw log-loss cost at ε = 3.
3. **Repair:** each hospital's own intercept removes at least 80% of that cost.
4. **Not repairable:** the AUROC cost is larger at ε = 1 than at ε = 8.
5. **Worth joining:** at ε = 3, the smallest quarter still has lower log loss than with their own local models (interval below 0).
6. **Prevention:** at ε = 3, the raw log-loss cost at clip norm 5 is less than half of that at clip norm 1.

Our newer synthetic results suggest that hypotheses 3 and 5 may well fail at clip norm 1, and that 3 depends on training length, which is fixed before the run. Both stay as written.

## Preliminary results (synthetic data only)

These show that the software works. They are not clinical evidence.

**One network: 40 hospitals of 500 to 3,000 stays, 5 seeds, clip norm 1** ([full tables](../results/calibration_study_synthetic.md)).

| Model | AUROC | Log loss, raw | Log loss, own intercept | Calibration in the large, raw |
| --- | --- | --- | --- | --- |
| Each hospital alone | 0.761 | 0.286 | 0.283 | −0.19 |
| Federated, no DP | 0.814 | 0.266 | 0.259 | −0.06 |
| Clipping only (not private) | 0.813 | 0.330 | 0.266 | +1.48 |
| ε = 8 | 0.811 | 0.329 | 0.265 | +1.48 |
| ε = 3 | 0.809 | 0.330 | 0.266 | +1.49 |
| ε = 1 | 0.799 | 0.335 | 0.267 | +1.55 |

At ε = 3 the odds of death are about 4.4 times what the raw model predicts. Clipping causes this calibration damage, not noise: the control shows the same. Noise accounts for much of the loss in ranking.

**Ten more networks: 40 hospitals each, ε = 3, 2 seeds** ([full tables](../results/calibration_size_and_clipping.md)). One network is one draw, so we repeated the study on five networks of larger hospitals (500 to 3,000 stays) and five of small ones (150 to 900). Values are means over five networks.

| | Larger, clip norm 1 | Larger, clip norm 5 | Small, clip norm 1 | Small, clip norm 5 |
| --- | --- | --- | --- | --- |
| Raw log-loss cost | +0.068 | +0.003 | +0.034 | +0.012 |
| Cost with own intercept | +0.009 | +0.004 | +0.027 | +0.013 |
| AUROC cost | −0.008 | −0.010 | −0.027 | −0.024 |
| Networks where joining clearly helps the smallest quarter | 1 of 5 | 4 of 5 | 2 of 5 | 4 of 5 |

- **On-site repair depends on training length.** It closed 83% to 89% of the gap for larger hospitals and −9% to 36% for small ones. But on three networks of each kind, changing only the learning rate or number of rounds moved it from 5% to 91% (larger) and from −9% to 95% (small). So training length, not size, was the main cause.
- **Prevention works better than repair here.** At clip norm 5 little of the gap is left. This agrees with earlier work outside health care (Bu et al., 2023). Small hospitals still pay more, and their risks come out somewhat too high (calibration in the large −0.31).

**Limits.** All networks come from one simulator, whose design favours the own-intercept repair. The ten networks cover one ε and two clip norms, and the training-length check uses three networks of each kind.

**The rest of the system.** The prototype runs end to end and passed 122 automated tests on December 23, 2026. In a [5-seed test](../results/e8_e12_5_seeds.md), the quality check excluded all four hospitals with planted faults and no clean one; those faults had shifted calibration, not lowered AUROC. The hospital services have run only as separate processes on one machine, not across real hospitals.

## Data and standards

**Data.** eICU-CRD v2.0 (Pollard et al., 2018) has about 200,000 ICU stays from 208 US hospitals in 2014–2015, with each hospital's census region. The run includes only hospitals with at least 500 stays, so it can't speak for smaller ones. Development and the public repository use open demo data (eICU, MIMIC-IV) and synthetic data only.

**Patients.** Adults, first ICU stay of at least 24 hours, known discharge status. The model predicts death in hospital from 11 labs and 7 vital signs in the first 24 hours, plus age and sex. Discharge diagnoses are excluded because they give away the outcome.

**Standards.** Every hospital's data goes into OMOP CDM 5.4, from eICU tables or HL7 FHIR R4 (with US Core), using LOINC codes and UCUM units and OHDSI vocabularies (local concept IDs until these are loaded). The risk card uses HL7 CDS Hooks. Mapping admission diagnoses from ICD to SNOMED CT is a stretch goal. Canadian hospitals code diagnoses in ICD-10-CA and CCI, so a Canadian version would need its own maps.

## Privacy, security and data access

*Diagram: Patient rows stay inside each hospital; only masked updates move up (hospital, region and national tiers)*

**What is protected.** The unit is one patient: one stay each, δ = 10⁻⁵. DP is applied to training inside the hospital, before any model update leaves.

| Who might look | Protection |
| --- | --- |
| Regional or national aggregator | Secure aggregation: it sees only sums, and a hospital refuses groups below its minimum size |
| Someone with the released model | Patient-level DP, tested with membership-inference and one-run audits |
| Impostor or eavesdropper | Mutual TLS: both sides prove who they are |
| Aggregator colluding with all but one hospital in a region | DP only; measured in E9 |

Regions with fewer than three hospitals are merged before secure aggregation. Each hospital enforces its own policy file on every request and logs refusals. It withholds its test-set size and death rate if its test deaths or survivors are above 0 but below its minimum cell size.

**What is not protected.** ε covers training only. Normalisation statistics and the shared intercept use secure aggregation but not DP, and validation patients are not covered by DP. Malicious aggregators, hospitals that poison the model, side-channel attacks, trusted hardware and certificate revocation are out of scope ([known gaps](../13-known-gaps.md)).

**Data-access rules.**

- Every team member needs their own PhysioNet credentials. Real-eICU experiments start only after every member is credentialed.
- Credentialed runs happen only on a credentialed member's own machine ([runbook](../12-real-eicu-runbook.md)), with data outside synced folders.
- No credentialed data, or anything derived from it, goes to an online service or AI assistant.
- Only aggregate summaries leave that machine. Small cells are suppressed, and every hospital average in E13 rests on at least 4 hospitals. Per-hospital values are never shared.
- A pre-commit hook blocks data files from the repository.

**Governance and ethics.** Following PHIPA, the custodian keeps personal health information and only protected aggregates leave. EDPB Opinion 28/2024 says whether an AI model is anonymous must be judged case by case. We extend that to updates: we treat updates and weights as personal information unless DP and attack evidence support anonymity. We use only de-identified data under the PhysioNet agreement, make no re-identification attempts, and publish code and synthetic data only. We will ask the instructors whether research-ethics review is needed.

## Evaluation plan

E13 is the main result; the rest support it. Criteria are set before the real-data runs.

| Experiment | Question | Success criterion |
| --- | --- | --- |
| **E13** | What does DP cost each hospital, and can it be repaired or prevented? | The six hypotheses, each judged as written |
| E1–E4 | Local-only, centralised, flat and regional training | E4 (regional) within 0.02 AUROC of E3 (flat), with fewer national rounds |
| E5 | Does secure aggregation change the model? | Same weights as E4 to 10⁻⁶ |
| E7 | Privacy against accuracy at ε = 1, 3, 8 | At ε = 3, pooled AUROC drop ≤ 0.05; worst hospital reported |
| E8 | Does the quality check catch faulty hospitals? | All 4 fault types caught, no false alarms |
| E6, E9–E12 | Record-level DP; thin regions; hospital intercepts; DP synthetic data | Comparisons reported |
| CDS | Does the score reach the workflow? | Valid card for every test request; p95 under 500 ms on a laptop |

Patients are split 60/20/20 into training, validation and test sets inside each hospital, the same in every experiment, with five seeds each. The privacy audits must pass: the measured lower bound on ε may never exceed the claimed ε, and must exceed 0.5 with noise off, to show that the audit can detect a leak.

## Timeline

| Week | Work |
| --- | --- |
| 1–5 | Individual quizzes and literature review; PhysioNet applications in week 1 |
| 6–7 | Move this draft into the LEARN template; check every reference; agree on the hypotheses |
| 8 | **Proposal due (15%)**; one-seed trial of the real-data run |
| 9 | Full five-seed run |
| 10–11 | Consultation with instructors; documentation draft; demo rehearsal |
| 12 | **Demo (20%)** |
| 13 | **Documentation (10%) and individual oral defence (20%)** |

## Team roles, resources and budget

| Role | Owns |
| --- | --- |
| A: Standards and data | Hospital data conversion, code mapping, quality check, patient selection |
| B: Privacy and learning | Federated training, secure aggregation, DP, log, risk card |
| C: Evaluation and audit | Privacy audits, metrics, statistics, demo, documentation |

Each member must be able to explain all three roles. A two-person team splits role C. The core study, the hospital services and coordinator, the policy and query layers, and DP synthetic data still need an owner.

**Resources.** Laptops, PhysioNet credentials and open-source software. **Budget.** No cost: no cloud compute, paid data or licensed software.

**Feasibility.** The real-data script was rehearsed on synthetic files in eICU's layout. It was estimated to take at most 5 to 6 hours on 2 cores, but that was before clip norm 5 was added, so the run will take longer and the estimate must be redone. A real deployment would also need network links, legal agreements and staff, which we do not measure.

## Risks

| Risk | Likelihood | Mitigation |
| --- | --- | --- |
| Late PhysioNet credentials | Medium | Apply in week 1; meanwhile work on open and synthetic data |
| DP makes the model useless at small hospitals | Medium–high | Small hospitals are analysed separately; a collapse is reported as a finding |
| Results depend on the clip norm | High | Run both norms, chosen in advance on synthetic data; the clip norm is not tuned on real data |
| Quality check excludes too many real hospitals | Medium | Calibrate on the open demo; report every exclusion |
| eICU has no calendar dates, so stay order is assumed | Medium | Use the first stay; state the assumption and test sensitivity |
| Real-data run fails or runs out of resources | Medium | Try the open demo first; the script checks its inputs and resumes after a failure |
| A shared summary reveals a hospital, or credentialed data reaches an online AI tool | Low, but severe | Data-access rules above, as a written team rule; AI sees code and synthetic data only |
| A member can't explain AI-assisted code | Medium | Weekly walkthroughs; each member rebuilds one module; [tutorial](../20-tutorial.md) |

## Impact and possible harms

Small hospitals have the least data of their own, and in our synthetic results they still paid more after the clip norm was raised. We therefore report results by hospital size, not only as an average.

- Privacy numbers read without their unit and threat model, or a private model that understates risk, can falsely reassure.
- A model trained on US data from 2014–2015 may not suit Canadian ICUs today.
- A risk score can invite over-reliance, so the card shows its inputs, its validation scope and that it is a research prototype.

## AI-use disclosure

This draft, the literature search behind it and the prototype code were produced with substantial help from a generative AI assistant (Claude). Under the course GenAI policy, the team will revise the text, verify every reference, and be ready to explain every claim, design choice and line of code without AI in the individual oral defence.

## References

The AI assistant checked entries without \[verify\] against the source on December 23, 2026. Entries marked \[verify\] still need that check, and the team checks every entry by hand before submission. On December 28, 2026 the assistant also compared the authors, title, year and pages of every entry except number 15 with the publisher's, PubMed's or arXiv's record. That check says nothing about whether a source supports the claim it is cited for. Numbers 1–23 match the term kit's reading list, so some entries are background and not cited above.

1. Abadi M, Chu A, Goodfellow I, et al. Deep learning with differential privacy. ACM CCS 2016:308–318. [doi:10.1145/2976749.2978318](https://doi.org/10.1145/2976749.2978318) \[verify\]
2. Bonawitz K, Ivanov V, Kreuter B, et al. Practical secure aggregation for privacy-preserving machine learning. ACM CCS 2017:1175–1191. [doi:10.1145/3133956.3133982](https://doi.org/10.1145/3133956.3133982) \[verify\]
3. Carlini N, Chien S, Nasr M, Song S, Terzis A, Tramèr F. Membership inference attacks from first principles. IEEE S&P 2022:1897–1914. [doi:10.1109/SP46214.2022.9833649](https://doi.org/10.1109/SP46214.2022.9833649) \[verify\]
4. Dayan I, Roth HR, Zhong A, et al. Federated learning for predicting clinical outcomes in patients with COVID-19. Nature Medicine 2021;27:1735–1743. [doi:10.1038/s41591-021-01506-3](https://doi.org/10.1038/s41591-021-01506-3) \[verify\]
5. European Data Protection Board. Opinion 28/2024 on certain data protection aspects related to the processing of personal data in the context of AI models. December 2024. \[verify\]
6. Hatamizadeh A, Yin H, Molchanov P, et al. Do gradient inversion attacks make federated learning unsafe? IEEE Transactions on Medical Imaging 2023;42(7):2044–2056. [doi:10.1109/TMI.2023.3239391](https://doi.org/10.1109/TMI.2023.3239391) \[verify\]
7. HL7 International. CDS Hooks specification. [cds-hooks.hl7.org](https://cds-hooks.hl7.org/) \[verify\]
8. HL7 International. FHIR R4. [hl7.org/fhir/R4](https://hl7.org/fhir/R4/) \[verify\]
9. HL7 International. FHIR to OMOP Implementation Guide (Vulcan), v1.0.0, April 30, 2026. [hl7.org/fhir/uv/omop/INFORMATIVE1](https://hl7.org/fhir/uv/omop/INFORMATIVE1/) (version 2.0.0 followed on December 18, 2026) \[verify\]
10. Hripcsak G, Duke JD, Shah NH, et al. Observational Health Data Sciences and Informatics (OHDSI): opportunities for observational researchers. Studies in Health Technology and Informatics 2015;216:574–578. [doi:10.3233/978-1-61499-564-7-574](https://doi.org/10.3233/978-1-61499-564-7-574) \[verify\]
11. Kaissis G, Ziller A, Passerat-Palmbach J, et al. End-to-end privacy preserving deep learning on multi-institutional medical imaging. Nature Machine Intelligence 2021;3:473–484. [doi:10.1038/s42256-021-00337-8](https://doi.org/10.1038/s42256-021-00337-8) \[verify\]
12. Liu L, Zhang J, Song SH, Letaief KB. Client-edge-cloud hierarchical federated learning. IEEE ICC 2020. [doi:10.1109/ICC40277.2020.9148862](https://doi.org/10.1109/ICC40277.2020.9148862) \[verify\]
13. McMahan B, Moore E, Ramage D, Hampson S, Agüera y Arcas B. Communication-efficient learning of deep networks from decentralized data. AISTATS 2017, [PMLR 54:1273–1282](https://proceedings.mlr.press/v54/mcmahan17a.html) \[verify\]
14. NIST. SP 800-226: Guidelines for evaluating differential privacy guarantees. March 2025. [doi:10.6028/NIST.SP.800-226](https://doi.org/10.6028/NIST.SP.800-226) \[verify\]
15. Ontario. Personal Health Information Protection Act, 2004 (PHIPA). \[verify\]
16. Pati S, Baid U, Edwards B, et al. Federated learning enables big data for rare cancer boundary detection. Nature Communications 2022;13:7346. [doi:10.1038/s41467-022-33407-5](https://doi.org/10.1038/s41467-022-33407-5) \[verify\]
17. Pfohl SR, Dai AM, Heller K. Federated and differentially private learning for electronic health records. Machine Learning for Health (ML4H) at NeurIPS 2019, extended abstract. [arXiv:1911.05861](https://arxiv.org/abs/1911.05861)
18. Pollard TJ, Johnson AEW, Raffa JD, et al. The eICU Collaborative Research Database, a freely available multi-center database for critical care research. Scientific Data 2018;5:180178. [doi:10.1038/sdata.2018.178](https://doi.org/10.1038/sdata.2018.178) \[verify\]
19. Rieke N, Hancox J, Li W, et al. The future of digital health with federated learning. npj Digital Medicine 2020;3:119. [doi:10.1038/s41746-020-00323-1](https://doi.org/10.1038/s41746-020-00323-1) \[verify\]
20. Sheller MJ, Edwards B, Reina GA, et al. Federated learning in medicine: facilitating multi-institutional collaborations without sharing patient data. Scientific Reports 2020;10:12598. [doi:10.1038/s41598-020-69250-1](https://doi.org/10.1038/s41598-020-69250-1) \[verify\]
21. Steinke T, Nasr M, Jagielski M. Privacy auditing with one (1) training run. NeurIPS 2023. [arXiv:2305.08846](https://arxiv.org/abs/2305.08846) \[verify\]
22. Teo ZL, Jin L, Liu N, et al. Federated machine learning in healthcare: a systematic review on clinical applications and technical architecture. Cell Reports Medicine 2024;5(2):101419. [doi:10.1016/j.xcrm.2024.101419](https://doi.org/10.1016/j.xcrm.2024.101419) (an [erratum](https://doi.org/10.1016/j.xcrm.2024.101481) added the third author)
23. Yousefpour A, Shilov I, Sablayrolles A, et al. Opacus: user-friendly differential privacy library in PyTorch. [arXiv:2109.12298](https://arxiv.org/abs/2109.12298), 2021. \[verify\]
24. Kerkouche R, Ács G, Castelluccia C, Genevès P. Privacy-preserving and bandwidth-efficient federated learning: an application to in-hospital mortality prediction. ACM Conference on Health, Inference, and Learning (CHIL) 2021. [doi:10.1145/3450439.3451859](https://doi.org/10.1145/3450439.3451859) (checked against the open-access HAL copy, hal-03160473)
25. Tertulino R, Alencar L, Almeida R. Protocol choices matter more than the aggregation algorithm: federated learning for in-hospital mortality prediction in care-unit and multi-hospital federations. Preprint, 2026. [arXiv:2610.17265](https://arxiv.org/abs/2610.17265)
26. Vatani H, Ebrahimi Atani R. FedSelect-ME: a secure multi-edge federated learning framework with adaptive client scoring. Preprint, 2025. [arXiv:2511.01898](https://arxiv.org/abs/2511.01898)
27. Zhang H, Li X, Sen P, Roukos S, Hashimoto T. A closer look at the calibration of differentially private learners. NeurIPS 2022 workshop on Algorithmic Fairness through the Lens of Causality and Privacy. [arXiv:2210.08248](https://arxiv.org/abs/2210.08248)
28. Maddock S, Cormode G, Maple C. Private federated multiclass post-hoc calibration. Preprint, 2025. [arXiv:2510.01987](https://arxiv.org/abs/2510.01987) \[verify\]
29. Bu Z, Wang H, Dai Z, Long Q. On the convergence and calibration of deep learning with differential privacy. [arXiv:2106.07830](https://arxiv.org/abs/2106.07830), version 6, 2023. \[verify\]
30. Nehzati M. Federated learning for 30-day readmission prediction: a controlled evaluation of federation effects versus algorithm standardization across 47 healthcare institutions. Informatics in Medicine Unlocked 2026;64:101772. [doi:10.1016/j.imu.2026.101772](https://doi.org/10.1016/j.imu.2026.101772) \[verify\]
