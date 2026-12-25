# 6. Harmonisation: getting every hospital onto the same codes and units

## Why it matters

The same lab test can arrive as `creatinine` in mg/dL at one hospital, as a local code `CREA` in µmol/L at another, and as a FHIR Observation with a LOINC code at a third. A shared model trained on that mix learns nonsense, and once updates are masked nobody can see which hospital caused it. So every hospital converts to one standard first.

## Target: OMOP CDM 5.4 (subset)

Each hospital gets its own DuckDB file with these tables (`harmonifl/omop.py`):

| Table | Holds |
|---|---|
| `concept` | The concepts used (LOINC measurements, UCUM units, gender, race and ethnicity, visit types) |
| `source_to_concept_map` | Local names and codes → standard concepts (Usagi-style) |
| `care_site` | The hospital |
| `person` | One row per patient (hashed id, year of birth, gender, race and ethnicity) |
| `visit_occurrence` | Hospital stays, with discharge disposition |
| `visit_detail` | ICU stays inside a hospital stay |
| `measurement` | Labs and vitals: concept, value, unit, time, source value |
| `death` | Death date and time |

Unmapped source codes are kept with `measurement_concept_id = 0`, so the quality gate can count them.

## Vocabulary: 18 measurements

`harmonifl/vocab.py` defines the measurements, their LOINC codes, standard UCUM units and plausible ranges:

| Measure | LOINC | Unit | Plausible range |
|---|---|---|---|
| Creatinine | 2160-0 | mg/dL | 0.1–25 |
| Urea nitrogen (BUN) | 3094-0 | mg/dL | 1–250 |
| Sodium | 2951-2 | mmol/L | 100–190 |
| Potassium | 2823-3 | mmol/L | 1–10 |
| Glucose | 2345-7 | mg/dL | 10–2000 |
| White cells | 6690-2 | 10*3/uL | 0.1–300 |
| Haemoglobin | 718-7 | g/dL | 2–25 |
| Haematocrit | 4544-3 | % | 5–75 |
| Platelets | 777-3 | 10*3/uL | 1–2000 |
| Bicarbonate | 1963-8 | mmol/L | 2–60 |
| Lactate | 2524-7 | mmol/L | 0.1–30 |
| Heart rate | 8867-4 | /min | 10–300 |
| Respiratory rate | 9279-1 | /min | 2–80 |
| SpO2 | 59408-5 | % | 40–100 |
| Temperature | 8310-5 | Cel | 25–45 |
| Systolic BP | 8480-6 | mm[Hg] | 30–300 |
| Diastolic BP | 8462-4 | mm[Hg] | 10–200 |
| Mean BP | 8478-0 | mm[Hg] | 20–250 |

Unit conversions (`UNIT_CONVERSIONS`) include creatinine µmol/L → mg/dL (÷ 88.42), BUN and glucose mmol/L → mg/dL, lactate mg/dL → mmol/L, haemoglobin g/L → g/dL, haematocrit L/L → %, and temperature °F → °C.

Concept ids are local placeholders in the 2,000,000,000+ range until the real OHDSI Athena vocabulary is loaded with `Vocabulary.load_athena(path)` (`test_athena_swap` checks the swap).

## The concept map

`harmonifl/mappings/source_to_concept_map.csv` maps source names to LOINC:

- `EICU_LAB`: eICU lab names (e.g. `creatinine`, `BUN`) → LOINC
- `EICU_VITAL`: eICU vital columns (e.g. `heartrate`, `sao2`) → LOINC
- `LOCAL_FHIR`: one hospital's local codes (`LACT`, `CREA`) → LOINC

## eICU → OMOP (`adapters/eicu.py`)

- eICU stores times as minute offsets from ICU admission. The adapter anchors them to timestamps: each patient gets a fixed shift, and a patient's stays are spaced 120 days apart in chronological order (by discharge year, then hospital stay id).
- Lab units are normalised; if a lab has no unit, eICU's usual unit for that lab is assumed (`EICU_DEFAULT_LAB_UNITS`), and the share of assumed units is reported by the quality gate.
- Vitals have implicit units in eICU, so a Fahrenheit site can only be caught by plausibility checks.

## FHIR R4 ↔ OMOP (`adapters/fhir.py`)

`render` turns a hospital's eICU tables into FHIR R4 resources (validated with `fhir.resources` R4B models). `to_omop` ingests FHIR following the HL7 FHIR-to-OMOP (Vulcan) guidance:

- only Observations with status `final`, `amended` or `corrected` are mapped (entered-in-error duplicates are dropped);
- LOINC codings are preferred; local codings go through `source_to_concept_map`;
- the `valueQuantity` UCUM code drives unit normalisation;
- an Encounter with `partOf` is an ICU stay (`visit_detail`), otherwise a hospital stay (`visit_occurrence`);
- datetimes carry a time zone (`+00:00`), as FHIR requires.

## Race and ethnicity

eICU records race and ethnicity in one field, `ethnicity`. Each value maps to the OMB category it names, and that category to its OMOP standard concept, as in the [HL7 FHIR-to-OMOP guide](https://hl7.org/fhir/uv/omop/INFORMATIVE1/en/RaceAndEthnicity.html):

| eICU `ethnicity` | OMB category | `race_concept_id` | `ethnicity_concept_id` |
|---|---|---|---|
| Caucasian | 2106-3 White | 8527 | 0 |
| African American | 2054-5 Black or African American | 8516 | 0 |
| Asian | 2028-9 Asian | 8515 | 0 |
| Native American | 1002-5 American Indian or Alaska Native | 8657 | 0 |
| Hispanic | 2135-2 Hispanic or Latino | 0 | 38003563 |
| Other/Unknown, or blank | none | 0 | 0 |

The half a value doesn't name stays 0, unknown: a Hispanic patient's race, and everyone else's ethnicity (reading "Caucasian" as "not Hispanic" would be a guess). The eICU string is kept as `race_source_value`. These are standard OMOP ids already, like gender's, and `vocab.verify_standard_ids` checks their names against an Athena download.

A FHIR hospital sends the same thing on each Patient as the [US Core](https://hl7.org/fhir/us/core/StructureDefinition-us-core-race-definitions.html) `us-core-race` and `us-core-ethnicity` extensions: the OMB category as `ombCategory` (code system `urn:oid:2.16.840.1.113883.6.238`), and eICU's string as the race extension's `text`, which US Core requires and `to_omop` keeps as `race_source_value`. Ingest follows the FHIR-to-OMOP guide and OHDSI's [THEMIS convention](https://ohdsi.github.io/Themis/multiple_races_per_person.html):

- one OMB category gives its concept, from all five race categories and both ethnicity categories;
- several races give 1546847, "More than one race";
- null flavours (`UNK`, `ASKU`) and codes from other systems name no category, so they give 0.

Not done: the guide also writes each of several races to OBSERVATION, a table this subset doesn't have, and `detailed` codes are not read. Nothing uses these columns yet: race and ethnicity are not model features, and no query groups by them.

## Real eICU staging (`network.build_network_from_eicu`)

For credentialed eICU-CRD on your own machine: the large tables are staged to Parquet keeping only the 11 in-scope labs, the window −1440 to +2880 minutes around ICU admission, and each 5-minute vital labelled with its hour. Then one OMOP database is built per hospital with at least `--min-stays` stays (500 by default in the runbook), from that hospital's hourly medians of the vitals, so memory follows the largest hospital rather than the whole table. See the [runbook](12-real-eicu-runbook.md).

## How harmonisation quality is measured

- Mapping coverage: share of distinct source codes, and of rows, mapped to standard concepts.
- Unit conformance: share of values carrying the expected UCUM unit.
- Plausibility: share of values in range, per measurement.
- Downstream effect: model accuracy with and without faulty sites (E8).

All of these are checks in the [data-quality gate](07-data-quality-gate.md).

## Checks that this works

- `test_fhir_path_equals_eicu_path`: same ids, times, values and units from both paths.
- `test_fhir_resources_validate_as_r4`: rendered resources validate against R4 models.
- `test_race_and_ethnicity_reach_omop_by_both_paths`: every eICU `ethnicity` value, and a blank, gets the concepts in the table above, and a FHIR hospital's US Core extensions (valid R4, in US Core's shape) give the same concepts and source value.
- `test_fhir_race_and_ethnicity_follow_the_fhir_to_omop_guide`: several races, null flavours, another code system, and the OMB categories eICU never gives.
- `test_si_units_are_converted`: SI-unit hospitals end up in standard units.
- `test_node_dbs_hold_only_their_hospital`: each database holds only its own hospital.
