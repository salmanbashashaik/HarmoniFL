# 8. Cohort and features: how the dataset is built

Every hospital runs the same query on its own OMOP database (`harmonifl/cohort.py`) and gets one row per patient: 74 numbers about their first day in the ICU, plus whether they died in hospital. One query works everywhere because harmonisation already gave every hospital the same codes and units.

## Who is included (`CohortSpec`)

| Rule | Default |
|---|---|
| Age | ≥ 18 (`min_age`) |
| ICU stay length | ≥ 24 hours (`min_icu_hours`) |
| Discharge location (disposition) | Recorded |
| Stays per patient | First ICU stay only (`first_stay_only=True`) |
| Implausible values | Dropped from features (`drop_implausible=True`); still kept in OMOP and counted by the quality gate |

## What each row holds (`FEATURES`, 74 columns)

- `age`, `male`
- For each of the 18 measurements, the mean, min and max over the first 24 hours after ICU admission (54 columns), using only values with a mapped unit
- A `<measure>_missing` flag for each measurement not taken in that window (18 columns)
- The label: 1 if the patient died during the hospital admission that contains the ICU stay (or within a day of discharge), 0 otherwise

## Before training (`harmonifl/fl.py`)

1. **Split by patient**, inside each hospital: 60% training, 20% validation, 20% test, shuffled with a fixed seed.
2. **Log-transform skewed labs:** creatinine, BUN, glucose, white cells, platelets, lactate.
3. **Scale with network-wide statistics:** each hospital contributes sums, sums of squares and counts of its training features; these are added up through secure aggregation (per region), so no single hospital's statistics are seen (`federated_normalization`). Each hospital standardises with the network mean and SD.
4. **Missing values** become 0 after scaling (the network average); the missing flag records that they were filled. Values are clipped to ±6 SD.

## Why only the first stay

With one row per patient, DP-SGD's per-row guarantee becomes a per-patient guarantee. Using every stay (arm E6) gives more rows, but then DP protects each stay rather than each patient, and a patient with three stays gets roughly three times the exposure. E6 also uses a different test set, so compare its privacy unit, not its AUROC.

A patient treated at two hospitals still appears once at each. `harmonifl crosssite-check` counts how often that happens on real eICU (one aggregate number).

## Determinism

Rows are ordered by `visit_detail_id`, person ids are sorted before shuffling, and seeds use `zlib.crc32` rather than Python's salted `hash()`, so results are identical across processes.

## Checks

- `test_labels_match_ground_truth`: labels equal the generator's ground truth.
- `test_cds.py`: features built from FHIR at the bedside match the cohort features to 1e-6.

## Known gaps

- ~~The bedside service didn't wait for hour 24 and assumed the encounter start was ICU admission~~ Fixed in v0.6 (#3): it anchors on the ICU encounter or an ICU location, and returns "risk available from …" before hour 24. See [docs/11](11-cds-hooks.md).
- **Simple features.** Mean/min/max over 24 hours ignores trends. That is a deliberate choice for a first version (APACHE-style first-day summaries).
- **Few deaths per feature on the synthetic network** (roughly 3 deaths per feature), which is why calibration slopes stay below 1. Real eICU has far more events.
