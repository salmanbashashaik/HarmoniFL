# 11. Decision support: the HL7 CDS Hooks risk card

## What it does

`harmonifl serve` runs a small HTTP service (FastAPI) that implements the HL7 CDS Hooks `patient-view` hook. When a clinician opens a patient's chart, a CDS Hooks–capable EHR calls the service with the patient's FHIR data. The service builds the same features the federated model was trained on and returns one card with:

- the estimated in-hospital mortality risk;
- how many of the 18 measurements and how many observations were used;
- the model's provenance: model type, number of hospitals, hierarchical FL with secure aggregation, and its privacy guarantee (e.g. patient-level (3.0, 1e-05)-DP);
- a clear "research prototype, not for clinical use" label.

No data is stored. Code: `harmonifl/cds.py`.

## Run it

```bash
harmonifl suite --out runs/demo                     # or harmonifl demo; saves runs/demo/models/*.npz
harmonifl serve --model runs/demo/models/E7_eps3.npz --port 8080
curl localhost:8080/cds-services                    # discovery document
python scripts/cds_demo_request.py                  # sends one synthetic ICU patient, prints the card
```

Two released models are saved by the suite: `E7_eps3.npz` (patient-level DP, ε = 3) and `E5_no_dp.npz`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/cds-services` | Discovery: one service, hook `patient-view`, with prefetch templates for the Patient, the Encounter and an Observation search for the 18 LOINC codes |
| POST | `/cds-services/harmonifl-icu-mortality` | Takes a CDS Hooks request with `prefetch.patient`, `prefetch.encounter` and `prefetch.observations` (a FHIR Bundle); returns `{"cards": [...]}` |

Behaviour:

- **ICU admission** is taken from, in order: an Encounter with `partOf` (an ICU stay inside a hospital stay); the earliest `location` entry that mentions an ICU; the encounter start (the card then warns that this may be the hospital admission); the first observation.
- **Before hour 24** of the ICU stay the service returns an info card, "ICU mortality risk available from <time>", instead of a score, because the model only ever saw patients at hour 24. For replay, the latest observation with a supported status supplies the time after patient and ICU reference filtering. A test request may supply `context.now` explicitly.
- Missing `patient` or `observations` in the prefetch → HTTP 412.
- Fewer than 5 of the 18 measurements present → an info card saying there isn't enough ICU data.
- Only Observations with status final, amended or corrected are used; units are converted to UCUM standard units; implausible values are dropped. This mirrors the training cohort.
- Indicator: `critical` at ≥ 30%, `warning` at ≥ 10%, otherwise `info`. These thresholds are illustrative, not clinically validated.
- CORS is enabled so browser-based EHR simulators (e.g. the CDS Hooks sandbox) can call it.

## Checks

- `tests/test_cds.py`: discovery, a full request, the 412 path, features built from FHIR matching the cohort features to 1e-6, the hour-24 wait, and the three ways of finding ICU admission.
- A live call during development returned a card with 7.7% risk from 16 of 18 inputs.

## Known gaps

1. ~~No 24-hour wait~~ and 2. ~~ICU admission time~~: fixed in v0.6 (#3).
3. **Not connected to a real EHR.** Tested with synthetic FHIR requests only.
4. **Actionability.** A mortality risk rarely changes one patient's care; a deterioration target would make the card more useful. See [Vision](01-vision-and-problem.md#honest-framing-where-wed-push-back-on-ourselves).
5. **Where it doesn't mirror the cohort.** It reads only LOINC codings, while training also maps a hospital's local codes; it checks none of the cohort's rules on who is in; it scores with the network's intercept, not a hospital's own; and the model file carries the network's normalisation statistics, which aren't DP. Shown in [docs/22](22-how-it-works.md#9-risk-card-the-model-at-the-bedside-through-the-ehr), listed in [docs/13](13-known-gaps.md#decision-support-doc).
