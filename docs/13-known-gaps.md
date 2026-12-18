# 13. Known gaps and limitations

Be upfront about these in reports, meetings and the oral defence. Each links to where it is discussed. Every open gap has a GitHub issue (#n); struck-through items were fixed in v0.6–v0.8.

## System and deployment

| Gap | Impact | Fix |
|---|---|---|
| ~~Everything runs as one program on one machine~~ | Fixed in v0.7: hospital nodes and a coordinator over HTTP ([docs/17](17-networked-federation.md)) | — |
| Still synthetic data on one machine | Not yet across real machines or real hospitals | Run nodes on separate machines; real eICU (#22–#24) |
| Container image not yet built | Dockerfile and compose file are untested | Build and run them (#8) |
| No steward console | Privacy officers can't approve studies or browse the ledger in a UI | #11 |
| ~~No per-hospital policy file~~ | Fixed in v0.8 ([docs/18](18-policy-and-query.md)) | Consent and code-level generalisation are Topic 2 (#16) |
| Bearer tokens, not mTLS | Weak authentication between nodes and coordinator | #9 |
| In-process orchestration, not Flower | Not a standard framework | Stretch (#21) |

## Data and harmonisation

| Gap | Impact |
|---|---|
| Synthetic data only so far | Numbers show the software works, not clinical performance |
| eICU stay ordering assumed (discharge year, then hospital stay id) | Unverified on real eICU |
| Race/ethnicity not mapped | Concept 0 |
| Vitals have implicit units in eICU | A Fahrenheit site is caught only by plausibility checks |
| Missing lab units are assumed from eICU's usual unit | Share is reported by the gate; plausibility catches wrong guesses |
| Only an OMOP subset, local concept ids until Athena is loaded | No concept hierarchies yet |

## Data-quality gate ([doc](07-data-quality-gate.md))

| Gap | Impact |
|---|---|
| ~~Network death-share counts summed in plain view~~ | Fixed in v0.6 (#1) |
| ~~Raw counts under 11 could leave as check values~~ | Fixed in v0.6 (#2) |
| E8 has 2 seeds in the demo | Shows a calibration effect, not a ranking effect; use 5 seeds (#4) |
| Thresholds not calibrated on real eICU | Gate may exclude too many or too few real hospitals (#25) |

## Privacy ([doc](09-privacy.md))

| Gap | Impact |
|---|---|
| Secure aggregation has no dropout recovery and assumes an honest-but-curious aggregator | A dropped hospital stalls the round (#10); a malicious aggregator is out of scope |
| A single-hospital group isn't protected by secure aggregation | Flagged as thin; merge or keep (E9) |
| Normalisation statistics are secure-aggregated but not DP | Stated in the ledger |
| Laplace counts use numpy's sampler | Not hardened against floating-point attacks |
| Validation patients are not covered by DP | Round selection and recalibration use them without noise |
| One-run audit uses input canaries and a pure-DP bound | Lower bounds are loose |
| Cross-site patients can lose up to k·ε | Measured by `crosssite-check` on real eICU |
| Learning-rate grid is small (3 values) and DP arms tune on a proxy | The chosen rate may be suboptimal on real data; that's the price of an honest ε |

## Model and evaluation

| Gap | Impact |
|---|---|
| Calibration slope about 0.75 on synthetic data | About 3 deaths per feature; full Platt recalibration overfit (test slope 0.90 → 0.74), so intercept-only is the default |
| Only 3 seeds in the demo | Use 5+ for the report |
| Simple first-24-hour summary features | No trends |

## Decision support ([doc](11-cds-hooks.md))

| Gap | Impact |
|---|---|
| ~~Doesn't wait for hour 24 of the ICU stay~~ | Fixed in v0.6 (#3) |
| ~~Encounter start assumed to be ICU admission~~ | Fixed in v0.6 (#3); falls back with a warning |
| Not tested against a real EHR | Synthetic requests only |
| Mortality isn't very actionable at the bedside | Consider a deterioration target (#20) |
