# Individual preparation record

This AI-assisted checklist is for advance planning. The oral defence is individual and AI-free. Close assistants and practise explaining the code unaided. Keep your own record of what you have read and tested.

1. Read documents 01–16 in order. After each one, write down a claim, its supporting implementation and one limitation.
2. Inventory the exact revision with `git ls-files 'harmonifl/*.py'`. Include subpackages and any modules added after this checklist.
3. For each file, identify one caller, the input contract, a failure mode and a test. Trace one synthetic admission and one model update separately.

| Walkthrough | Modules to locate | Evidence to produce unaided |
|---|---|---|
| Admission to feature | synth, adapters, omop, vocab, network, cohort | A unit conversion, time boundary and missing-value example |
| Eligibility | dq, analytics and any policy modules | A reason to hold a release and what the caller sees |
| Training | fl, dp, secagg | Local versus shared state, accounting boundaries and assumptions |
| Evaluation | metrics, experiments, figures | A matched comparison and a case where ranking and calibration disagree |
| Accountability | ledger, share, audit package | A trace from release to report and one limitation |
| Interfaces | cli, cds and any network services | A request that must fail closed |

Use the [term kit question bank](term_kit.md) for a timed peer practice. Have a teammate choose an unfamiliar module. Explain a boundary case, predict the test outcome, run it and reconcile any difference. Repeat for every outstanding file. No individual assessment or reading is marked complete here.
