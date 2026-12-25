# 22. How it works: a study guide to the code

This guide walks through HarmoniFL's code in pipeline order, one part per section. Each section answers the same five questions: what the part does, why it is there, which few functions to read, a tiny example you can run, and what it does not protect. Read it next to the code: the functions it names are where the detail is.

Every example runs as written once the package is installed ([docs/20](20-tutorial.md), step 1) and prints exactly the output shown under it. `tests/test_docs.py` checks that, and that every function, test and file the guide names still exists.

This guide explains the code. It does not give answers for the individual assessments (the oral defence, the quizzes and Assignment 1), which are done alone and without AI. It was written with an AI assistant ([AI_DISCLOSURE.md](../AI_DISCLOSURE.md)).

| # | Part | Main code | Section |
|---|---|---|---|
| 1 | Harmonise | `adapters/`, `vocab.py`, `omop.py`, `network.py` | [below](#1-harmonise-every-hospital-onto-the-same-codes-and-units) |
| 2 | Quality gate | `dq.py` | [below](#2-quality-gate-each-hospital-checks-its-own-data-before-it-may-join) |
| 3 | Cohort and features | `cohort.py` | [below](#3-cohort-and-features-the-same-query-at-every-hospital-one-row-per-patient) |
| 4 | Federated learning | `fl.py` | [below](#4-federated-learning-one-model-trained-where-the-rows-are) |
| 5 | Secure aggregation | `secagg.py` | [below](#5-secure-aggregation-the-sum-without-any-one-hospitals-vector) |
| 6 | Differential privacy | `dp.py` | [below](#6-differential-privacy-a-bound-on-what-any-one-patient-can-change) |
| 7 | Audits | `audit/` | [below](#7-audits-attacking-our-own-training-to-test-the-privacy-claims) |
| 8 | Ledger | `ledger.py` | [below](#8-ledger-a-record-of-every-release-and-the-statement-made-from-it) |
| 9 | Risk card | `cds.py` | [below](#9-risk-card-the-model-at-the-bedside-through-the-ehr) |

## 1. Harmonise: every hospital onto the same codes and units

**What it does.** Inside each hospital, it turns that hospital's own records into an OMOP CDM 5.4 database, one DuckDB file per hospital. eICU-layout tables go through `harmonifl.adapters.eicu.to_omop`; a hospital that sends FHIR R4 goes through `harmonifl.adapters.fhir.to_omop`; both fill the same tables. Each lab and vital becomes a `measurement` row with a LOINC concept, a value in one standard UCUM unit and a timestamp, and the name, value and unit as the hospital recorded them are kept beside it. A name the concept map doesn't know is kept with concept 0, not dropped. Nothing leaves the hospital at this step.

**Why.** Every later step runs the same code at every hospital: the gate's checks, the cohort's features, the training. That only means something if creatinine is the same concept in the same unit everywhere. Once updates are masked by secure aggregation, nobody can see which hospital sent a bad one, so differences have to be removed before training, not found afterwards ([docs/06](06-harmonisation.md#why-it-matters)). Keeping the source values lets the gate measure how much was mapped, converted or assumed.

**Read these**, in this order:

1. `harmonifl.vocab.MEASURES`: the 18 measurements, each with its LOINC code, its standard unit and a plausible range. `harmonifl.vocab.UNIT_CONVERSIONS` lists every unit spelling the code converts, and `harmonifl.vocab.normalize` does one conversion: value × scale + offset, or nothing for a spelling it doesn't know.
2. `harmonifl/mappings/source_to_concept_map.csv`, loaded by `harmonifl.omop.load_source_to_concept_map`: eICU lab names, eICU vital columns and one FHIR hospital's local codes, each to a LOINC code.
3. `harmonifl.adapters.eicu.to_omop`: the eICU conversion, one OMOP table at a time. It calls `harmonifl.adapters.eicu.stay_times`, which turns eICU's minute offsets into timestamps, and `harmonifl.adapters.eicu.normalize_values`, which converts the units of many rows at once.
4. `harmonifl.adapters.fhir.to_omop`: the FHIR ingest. It maps only Observations whose status is final, amended or corrected; takes a LOINC coding first and otherwise looks a local code up in the map; converts by the `valueQuantity`'s UCUM code; and treats an Encounter with `partOf` as an ICU stay. `harmonifl.adapters.fhir.render` is the simulator's side: it writes a hospital's eICU tables as FHIR, with some entered-in-error duplicates and, at one hospital, local codes.
5. `harmonifl.omop.create_node_db`, which creates the tables in `harmonifl.omop.DDL`, and `harmonifl.omop.insert`, which loads them. `harmonifl.omop.person_id` makes the patient id.
6. `harmonifl.network.build_network`: for each synthetic hospital, the eICU or the FHIR path, then one database. `harmonifl.network.build_network_from_eicu` does the same for real eICU on your own machine ([docs/12](12-real-eicu-runbook.md)).

The tests are in `tests/test_harmonize.py`. `test_fhir_path_equals_eicu_path` shows that the two paths give the same patients, concepts, times and values.

**A tiny example.** One patient with one ICU stay, three labs and three vitals, as eICU tables with only the columns `to_omop` reads:

```python
import pandas as pd
from harmonifl.adapters import eicu
from harmonifl.omop import load_source_to_concept_map
from harmonifl.vocab import Vocabulary

vocab = Vocabulary()
stcm = load_source_to_concept_map(vocab)
tables = {
    "hospital": pd.DataFrame({"hospitalid": [7]}),
    "patient": pd.DataFrame({
        "patientunitstayid": [1001], "patienthealthsystemstayid": [501], "uniquepid": ["002-12345"],
        "gender": ["Female"], "age": ["> 89"], "ethnicity": ["Hispanic"], "hospitaladmitoffset": [-180],
        "hospitaldischargeyear": [2015], "hospitaldischargeoffset": [7200], "unitdischargeoffset": [2880],
        "hospitaldischargelocation": ["Home"], "hospitaldischargestatus": ["Alive"]}),
    "lab": pd.DataFrame({
        "patientunitstayid": [1001, 1001, 1001], "labresultoffset": [120, 120, 240],
        "labname": ["creatinine", "glucose", "troponin - I"], "labresult": [150.0, 140.0, 0.05],
        "labmeasurenamesystem": ["umol/L", None, "ng/mL"]}),
    "vitalPeriodic": pd.DataFrame({"patientunitstayid": [1001], "observationoffset": [60],
                                   "heartrate": [88.0], "temperature": [98.6]}),
    "vitalAperiodic": pd.DataFrame({"patientunitstayid": [1001], "observationoffset": [60],
                                    "noninvasivesystolic": [112.0]}),
}
omop = eicu.to_omop(tables, vocab, stcm)

p = omop["person"].iloc[0]
print("person", p.person_id, "born", p.year_of_birth, "gender", p.gender_concept_id,
      "race", p.race_concept_id, "ethnicity", p.ethnicity_concept_id)
stay, icu = omop["visit_occurrence"].iloc[0], omop["visit_detail"].iloc[0]
print("hospital stay", stay.visit_start_datetime, "to", stay.visit_end_datetime)
print("ICU stay     ", icu.visit_detail_start_datetime, "to", icu.visit_detail_end_datetime)
code = {cid: c for (_, c), cid in vocab.ids.items()} | {0: "0"}  # concept id -> LOINC or UCUM code
for m in omop["measurement"].itertuples():
    unit = m.unit_source_value if isinstance(m.unit_source_value, str) else "-"
    print(f"{m.measurement_source_value:>19} {m.value_source_value:>6} {unit:>6} ->"
          f" {m.value_as_number:7.3f} {code[m.unit_concept_id]:>6}  LOINC {code[m.measurement_concept_id]:<7}"
          f" {m.measurement_datetime}")
```

Output:

```text
person 2767070922733989729 born 1925 gender 8532 race 0 ethnicity 38003563
hospital stay 2015-03-26 00:00:00 to 2015-03-31 03:00:00
ICU stay      2015-03-26 03:00:00 to 2015-03-28 03:00:00
         creatinine  150.0 umol/L ->   1.696  mg/dL  LOINC 2160-0  2015-03-26 05:00:00
            glucose  140.0      - -> 140.000  mg/dL  LOINC 2345-7  2015-03-26 05:00:00
       troponin - I   0.05  ng/mL ->   0.050      0  LOINC 0       2015-03-26 07:00:00
          heartrate   88.0      - ->  88.000   /min  LOINC 8867-4  2015-03-26 04:00:00
        temperature   98.6      - ->  98.600    Cel  LOINC 8310-5  2015-03-26 04:00:00
noninvasivesystolic  112.0      - -> 112.000 mm[Hg]  LOINC 8480-6  2015-03-26 04:00:00
```

What it shows:

- The person id is a hash of eICU's `uniquepid` (`person_id`). eICU writes ages over 89 as "> 89", which becomes 90, so the year of birth is 2015 − 90 = 1925. Gender 8532 is OMOP's female concept. "Hispanic" gives the ethnicity concept 38003563 and leaves race unknown (0), because eICU's one field names one or the other ([docs/06](06-harmonisation.md#race-and-ethnicity)).
- eICU has no dates, only minutes counted from ICU admission. `stay_times` puts the hospital admission on 1 January of the discharge year plus a shift computed from the patient's id (84 days here, so 26 March), the ICU admission 180 minutes later (`hospitaladmitoffset` is −180), the ICU discharge 2,880 minutes after that and the hospital discharge 7,200. Each measurement sits at its own offset from ICU admission: the labs at +120 minutes are at 05:00.
- Creatinine in µmol/L is divided by 88.42, so 150 becomes 1.696 mg/dL. Glucose came with no unit, so eICU's usual unit for glucose, mg/dL, is assumed (`EICU_DEFAULT_LAB_UNITS`). Its source unit stays empty, which is how the gate counts assumed units.
- The concept map has no troponin, so that row keeps its value with concept 0 for both the measurement and the unit. The gate's `mapping_coverage_codes` and `mapping_coverage_rows` checks count rows like it.
- 98.6 is a Fahrenheit temperature, but eICU's vital columns carry no unit, so the adapter reads it as Celsius and passes it on unchanged. Nothing here catches it. The gate's `value_plausibility_worst_measure` check does, from the plausible range in `MEASURES` (25 to 45 °C): a synthetic hospital that records Fahrenheit fails it (`test_faults_fail_the_gate`).

**What it does not protect.**

- It is not a privacy step. Each hospital's OMOP database holds every patient's rows in full. It stays inside the hospital ([docs/05](05-pipeline.md)), and keeping it safe there is the hospital's own security. The person id is a SHA-256 hash of the `uniquepid` with no secret key, so anyone who knows a `uniquepid` can compute it: a stable pseudonym, not anonymity.
- It doesn't check that values are right. A Fahrenheit vital passes through, an assumed lab unit can be wrong, a unit spelling missing from `UNIT_CONVERSIONS` keeps its raw value with unit concept 0, and a lab recorded under the wrong name gets the wrong concept. The gate looks for these (section 2).
- The dates are invented. Intervals within a hospital stay are kept, and a patient's stays keep their order if eICU orders them by discharge year and then hospital stay id, which is unverified ([docs/13](13-known-gaps.md#data-and-harmonisation)). The calendar date, season and weekday mean nothing.
- Only 18 measurements are mapped. Anything else is concept 0 and never becomes a feature. The concept ids are local placeholders (2,000,000,001 and up) until the OHDSI vocabulary is loaded with `harmonifl.vocab.Vocabulary.load_athena`.
- eICU records race and ethnicity in one field, so at least one of the two is unknown for every patient ([docs/13](13-known-gaps.md#data-and-harmonisation)).

## 2. Quality gate: each hospital checks its own data before it may join

**What it does.** Inside each hospital, before any training, it runs twelve checks on the hospital's OMOP database and decides whether the hospital may join. Eleven need only the hospital's own data (`harmonifl.dq.local_checks`). The twelfth (`harmonifl.dq.reference_checks`) compares the hospital with the whole network, through two network totals summed under secure aggregation. Each check gives a value and compares it with a threshold. A hospital that fails any critical check sits out of training (`gate_excluded` in the results); two checks are only warnings. What leaves the hospital is the summary from `harmonifl.dq.gate`: the verdict and, for each check, its name, value, threshold and result, except that the two checks that are raw patient counts give their value only when it is 0.

**Why.** The mistakes section 1 lets through (a Fahrenheit vital, a unit labelled wrongly, a lab name the map lacks) don't stop the pipeline: they turn into features. Once updates are masked by secure aggregation, nobody can see which hospital sent a bad one, so a broken hospital has to be caught before training, where its data is ([docs/07](07-data-quality-gate.md#why-it-runs-inside-the-hospital)). The network comparison is for a fault no hospital can see on its own: recording only the deaths that happen in the ICU. A hospital's death rate can't show it, because hospitals' patients differ in how sick they are. Its share of deaths after ICU discharge, set against the network's, can.

**Read these**, in this order:

1. `harmonifl.dq.local_checks`: one SQL query per check, in the three groups OHDSI's DataQualityDashboard uses (conformance, completeness, plausibility). Each measurement's expected unit and plausible range come from `harmonifl.vocab.MEASURES`. Every check goes through `_check`, which rounds the value to four decimals and turns a missing value into 0, so a hospital with no measurements fails instead of passing. [docs/07](07-data-quality-gate.md#the-checks-harmonifldqpy) lists every check with its threshold.
2. `harmonifl.dq.reference_contribution`: the two counts a hospital adds to the network totals, its in-hospital deaths and how many of them came more than an hour after the end of the hospital stay's last ICU stay.
3. `harmonifl.dq.network_reference`: groups the hospitals by region, merges regions too small for secure aggregation (`harmonifl.secagg.merge_thin_groups`), adds each group's pairs with `harmonifl.secagg.secure_sum` (section 5) and adds up the group totals. Over the network, `harmonifl.coordinator.run` does the same over HTTP.
4. `harmonifl.dq.reference_checks`: the hospital's share of deaths after ICU discharge, divided by the network's. It passes at 0.25 or more ([docs/07](07-data-quality-gate.md#the-network-comparison)).
5. `harmonifl.dq.gate`: the summary that leaves the hospital. `passed` is true when every critical check passed. A check marked `is_count` gives its value only when it is 0, and `local=True` is the hospital's own view, with every value.
6. Where it runs: in the simulator, `harmonifl.experiments.prepare` gates every hospital and `harmonifl.experiments.run_suite` trains only on those that passed. On the network, each node answers with `harmonifl.node_service.HospitalNode.dq_gate`, which first checks that the hospital's policy allows a `dq_summary` release and then records the release in the node's ledger. `harmonifl.synth.inject_fault` plants the four faults the gate is tested against.

The tests are in `tests/test_dq_cohort.py`. `test_faults_fail_the_gate` plants each fault in turn and checks that the right check fails, `test_clean_network_passes_gate` passes every clean hospital, and `test_small_counts_leave_only_as_pass_fail` covers the count rule.

**A tiny example.** Three hospitals in one region, 150 to 200 ICU stays each: one clean, one that records temperatures in Fahrenheit and one that records only the deaths that happen in the ICU. The table is what each hospital sends out. The last line is arithmetic the coordinator can do with it, and the line above it gives the counts each hospital keeps inside, to compare:

```python
import itertools
import tempfile

import duckdb

from harmonifl import dq, synth
from harmonifl.network import build_network
from harmonifl.vocab import Vocabulary

tables = synth.generate(synth.SynthConfig(seed=1, regions={"West": 3}, n_unknown_region=0,
                                          stays_per_hospital=(150, 200)))
clean, fahrenheit, drift = sorted(tables["hospital"].hospitalid)
tables = synth.inject_fault(tables, fahrenheit, "temp_fahrenheit")
tables = synth.inject_fault(tables, drift, "label_drift")
names = {clean: "clean", fahrenheit: "Fahrenheit", drift: "ICU deaths only"}
with tempfile.TemporaryDirectory() as tmp:
    infos = build_network(tables, tmp, fhir_regions=())
    cons = {i.hospital_id: duckdb.connect(i.db_path, read_only=True) for i in infos}
    own = {h: dq.reference_contribution(con) for h, con in cons.items()}  # stays inside each hospital
    reference = dq.network_reference({str(h): v for h, v in own.items()},  # summed under secure aggregation
                                     {str(i.hospital_id): i.region for i in infos})
    shared = {h: dq.gate(dq.local_checks(con, Vocabulary()) + dq.reference_checks(con, reference))
              for h, con in cons.items()}  # what each hospital sends out
    for con in cons.values():
        con.close()

print(f"network: {reference[0]:.0f} in-hospital deaths, {reference[1]:.0f} of them after ICU discharge")
print(f"{'check':36}{'threshold':>9}" + "".join(f"{n:>17}" for n in names.values()))
for k, c in enumerate(shared[clean]["checks"]):
    cells = [shared[h]["checks"][k] for h in names]
    print(f"{c['name'] + ('' if c['critical'] else ' (warning)'):36}{c['threshold']:>9}"
          + "".join(f"{str(x['value']) + ('' if x['passed'] else ' FAIL'):>17}" for x in cells))
print(f"{'passed: joins training':45}" + "".join(f"{str(shared[h]['passed']):>17}" for h in names))

# The coordinator holds the totals and every shared ratio. Which counts fit them all?
D, W = (int(x) for x in reference)
ratio = {h: next(c["value"] for c in shared[h]["checks"] if c["name"] == "ward_death_share_vs_network")
         for h in names}
fits = {h: [(d, w) for d in range(D + 1) for w in range(min(d, W) + 1)
            if round(w / max(d, 1) / (W / D), 4) == ratio[h]] for h in names}
solutions = [combo for combo in itertools.product(*fits.values())
             if sum(d for d, _ in combo) == D and sum(w for _, w in combo) == W]
print("kept inside, (deaths, after ICU discharge):", [tuple(int(x) for x in own[h]) for h in names])
print("all counts that fit what the coordinator holds:", solutions)
```

Output:

```text
network: 53 in-hospital deaths, 15 of them after ICU discharge
check                               threshold            clean       Fahrenheit  ICU deaths only
mapping_coverage_codes                   0.95              1.0              1.0              1.0
mapping_coverage_rows                    0.98              1.0              1.0              1.0
required_measures_present                 0.9              1.0              1.0              1.0
unit_conformance                         0.99              1.0              1.0              1.0
value_plausibility_worst_measure         0.99              1.0         0.0 FAIL              1.0
lab_units_assumed_share (warning)         0.5              0.0              0.0              0.0
gender_completeness (warning)            0.95              1.0              1.0              1.0
outcome_completeness                     0.95              1.0              1.0              1.0
measurement_within_visit                 0.99              1.0              1.0              1.0
death_before_admission                      0              0.0              0.0              0.0
label_leakage_deaths_in_window              0              0.0              0.0              0.0
ward_death_share_vs_network              0.25           1.7667           1.1398         0.0 FAIL
passed: joins training                                    True            False            False
kept inside, (deaths, after ICU discharge): [(10, 5), (31, 10), (12, 0)]
all counts that fit what the coordinator holds: [((10, 5), (31, 10), (12, 0))]
```

What it shows:

- The network totals came from one secure sum over the three hospitals, which share a region. The clean hospital passes every check.
- The Fahrenheit hospital's temperatures all lie outside 25 to 45 °C, so its worst measurement has no plausible values (0.0). Its `unit_conformance` is still 1.0, because the adapter labelled those values Celsius (section 1): the unit is right on paper and the numbers aren't.
- The hospital that records only ICU deaths has 12 in-hospital deaths and none after ICU discharge, so its share is 0 and it fails. The other two score above 1 partly because its missing deaths pull the network's share down: the network totals count every hospital, the faulty ones too.
- The two count checks are 0, so their values leave. Had one been 2, the hospital would send `None` in its place and fail; the 2 would appear only in `dq.gate(checks, local=True)`.
- Every other value leaves exactly, to four decimals, not just as pass or fail. The last two lines show what that costs (below).

**What it does not protect.**

- **The ward-death ratio gives back the counts the secure sum hides.** The coordinator computed the network totals, so it can multiply each hospital's `ward_death_share_vs_network` by the network's share (15/53 here) and get that hospital's own share, a fraction of two of its counts. In the example only one set of counts fits the three shared ratios and the two totals, and it is each hospital's exact pair, which `reference_contribution` sent only masked. Four of those six counts are under 11, below which the project otherwise withholds counts. With only the network totals, the same arithmetic gives every hospital's pair on the `--small` network (6 of 6) and 5 of the 15 on the demo network, and narrows each of the other 10 to between 2 and 22 pairs. The networked coordinator also learns each region's totals, which can only narrow it further ([docs/13](13-known-gaps.md#data-quality-gate-doc)). Sending this check as pass/fail only, as the count checks are, would close the gap. It hasn't been done.
- **The totals reach every hospital.** Over the network, the coordinator sends the totals to each node to compare with, so a hospital can subtract its own pair. In a study of three hospitals, any two together learn the third's.
- **A hospital grades itself.** Each hospital runs the checks on its own data and reports the values; nothing checks that they are what its data gives. Malicious hospitals are outside the threat model ([docs/03](03-design-rationale.md#threat-model)).
- **It sees only what it measures.** A wrong value inside the plausible range passes (temperatures recorded 2 °C too high), and so does a measurement with at most 1% of its values out of range. The thresholds are DataQualityDashboard-style defaults, not calibrated on real eICU (#25). The network comparison is relative: if most hospitals lost their ward deaths, the network's share would be low too, and none of them would fail.
- **It protects calibration, not ranking.** In E8 (5 seeds), the planted faults didn't lower AUROC on the clean hospitals, and leaving the faulty hospitals out cost a little. What the gate removed was the faults' shift in calibration ([docs/07](07-data-quality-gate.md#what-e8-shows)).

## 3. Cohort and features: the same query at every hospital, one row per patient

**What it does.** Inside each hospital, one SQL query on the hospital's OMOP database picks the patients and builds the rows the model learns from: one row per patient, for the patient's first ICU stay, if the patient was at least 18, stayed in the ICU at least 24 hours and has a recorded hospital discharge location. Each row holds 74 numbers from the first 24 hours of that stay (`age`, `male`, and for each of the 18 measurements its mean, minimum and maximum, and a flag that is 1 when it wasn't measured) and the label: 1 if the patient died during the hospital stay that contains the ICU stay, otherwise 0. The rows stay inside the hospital.

**Why.** A shared model means something only if every hospital asks it the same question about the same kind of patient. Harmonisation (section 1) gave every hospital the same codes and units, so one query runs unchanged everywhere and gives the same 74 numbers and the same label. The prediction is made at hour 24 of the ICU stay from that first day's measurements, as first-day severity scores such as APACHE are, so a patient has to still be in the ICU at hour 24 to be in the cohort. One row per patient is a privacy choice: DP-SGD (section 6) protects each training row, so with one row per patient it protects each patient ([docs/08](08-cohort-and-features.md#why-only-the-first-stay)).

**Read these**, in this order:

1. `harmonifl.cohort.CohortSpec`: the rules and their defaults: age at least 18 (`min_age`), an ICU stay of at least 24 hours (`min_icu_hours`), a 24-hour feature window (`window_hours`), first ICU stay only (`first_stay_only`) and implausible values left out of the features (`drop_implausible`). `to_dict` is how a release records which cohort it counted, as the feasibility counts' ledger entries do.
2. `harmonifl.cohort.cohort_sql`: who is in, and the label, as one query over `visit_detail` (ICU stays), `visit_occurrence` (hospital stays), `person` and `death`. `stay_rank` numbers each patient's ICU stays by start time before any rule is applied. The age is the year of ICU admission minus the year of birth. `died` is true when the patient's death falls between the start of the hospital stay and a day after its end.
3. `harmonifl.cohort.build`: runs that query, then a second one for the features. It takes every `measurement` row of the ICU stay from admission up to, but not including, hour 24 that has a known unit (unit concept not 0) and, by default, lies inside the plausible range in `harmonifl.vocab.MEASURES`, and computes each measurement's mean, minimum and maximum. `harmonifl.cohort.FEATURES` lists the 74 columns in the order the model sees them. A missing flag is 1 when the measurement had no usable value in the window; its mean, minimum and maximum are then missing (NaN) too.
4. Who runs it: `harmonifl.experiments.prepare` builds two cohorts at every hospital, first stays and every stay (for E6), and a hospital node builds the first-stay cohort when it starts (`harmonifl.node_service.HospitalNode`). The same `cohort_sql` is what the feasibility counts count (`harmonifl.analytics.feasibility`), what `harmonifl query` groups (`harmonifl.query.answer`) and where the gate's `label_leakage_deaths_in_window` check looks (section 2), so "the cohort" is the same stays everywhere.
5. What happens to the rows next is section 4: `harmonifl.fl.Node` splits them by patient into training, validation and test (60/20/20) and takes the log of six skewed labs (`harmonifl.fl.LOG_KEYS`), and `harmonifl.fl.federated_normalization` scales every feature with means and standard deviations for the whole network ([docs/08](08-cohort-and-features.md#before-training-harmoniflflpy)).

The tests are in `tests/test_dq_cohort.py`: `test_labels_match_ground_truth` checks each label against the synthetic generator's own record of who died, and that no patient has two rows. `test_cds_hooks_card_matches_federated_cohort_features` in `tests/test_cds.py` checks that the bedside service builds the same 74 features from FHIR for a cohort patient (section 9). No test checks the rules one at a time; the example below exercises each of them, and `test_study_guide_examples_print_what_it_shows` runs it.

**A tiny example.** One hospital with six patients and eight ICU stays, as eICU tables, through section 1's adapter into an OMOP database, and then both cohorts: first stays (the default) and every stay (E6's). Patient A also has a few measurements:

```python
import tempfile

import pandas as pd

from harmonifl import cohort, omop
from harmonifl.adapters import eicu
from harmonifl.vocab import MEASURES, Vocabulary


def stay(unit_stay, hospital_stay, patient, age, icu_hours, status="Alive", location="Home", gender="Male"):
    """One eICU patient row: an ICU stay, and a hospital stay that ends a day after it."""
    return {"patientunitstayid": unit_stay, "patienthealthsystemstayid": hospital_stay, "uniquepid": patient,
            "gender": gender, "age": age, "ethnicity": "Caucasian", "hospitaladmitoffset": -60,
            "hospitaldischargeyear": 2015, "hospitaldischargeoffset": 60 * icu_hours + 1440,
            "unitdischargeoffset": 60 * icu_hours, "hospitaldischargelocation": location,
            "hospitaldischargestatus": status}


patient = pd.DataFrame([
    stay(101, 11, "A", "18", 48),                                           # exactly 18
    stay(102, 12, "B", "17", 48),                                           # 17 years old
    stay(103, 13, "C", "58", 24), stay(104, 14, "C", "58", 72, "Expired", "Death"),  # 24 hours; dies later
    stay(105, 15, "D", "80", 48, location=""),                              # no discharge location
    stay(106, 16, "E", "> 89", 72, "Expired", "Death", gender="Female"),     # dies in hospital
    stay(107, 17, "F", "45", 10), stay(108, 18, "F", "45", 48),             # first ICU stay 10 hours
])
tables = {
    "hospital": pd.DataFrame({"hospitalid": [7]}),
    "patient": patient,
    "lab": pd.DataFrame({"patientunitstayid": [101, 101], "labresultoffset": [120, 120],
                         "labname": ["creatinine", "glucose"], "labresult": [150.0, 140.0],
                         "labmeasurenamesystem": ["umol/L", "mg%"]}),
    "vitalPeriodic": pd.DataFrame({"patientunitstayid": [101, 101, 101, 101],
                                   "observationoffset": [60, 720, 1440, 60],
                                   "heartrate": [80.0, 100.0, 150.0, None],
                                   "temperature": [None, None, None, 98.6]}),
    "vitalAperiodic": pd.DataFrame({"patientunitstayid": [101], "observationoffset": [60],
                                    "noninvasivesystolic": [112.0]}),
}
vocab = Vocabulary()
stcm = omop.load_source_to_concept_map(vocab)
with tempfile.TemporaryDirectory() as tmp:
    con = omop.create_node_db(f"{tmp}/hospital.duckdb", vocab, stcm)
    omop.insert(con, eicu.to_omop(tables, vocab, stcm))
    first = cohort.build(con, vocab)  # the default CohortSpec(): first ICU stay only
    every = cohort.build(con, vocab, cohort.CohortSpec(first_stay_only=False))  # E6's cohort
    con.close()

who = dict(zip(patient.patientunitstayid, patient.uniquepid))
for name, frame in (("first ICU stay only", first), ("every stay (E6)", every)):
    print(f"{name:21}" + "  ".join(f"{who[s]}/{s} label {y}" for s, y in zip(frame.visit_detail_id, frame.label)))
print(len(cohort.FEATURES), "features:", ", ".join(cohort.FEATURES[:5]), "...", cohort.FEATURES[-1])
print("age", list(first.age), "male", list(first.male))
rows = first.set_index("visit_detail_id")
for key in ("heart_rate", "creatinine", "glucose", "sbp", "temperature"):
    print(f"A {key:12}" + "".join(f"{agg} {rows.loc[101, f'{key}_{agg}']:7.3f}   " for agg in cohort.AGGS)
          + f"missing {rows.loc[101, f'{key}_missing']:.0f}")
missing = {who[s]: int(sum(rows.loc[s, f"{m.key}_missing"] for m in MEASURES)) for s in rows.index}
print("measurements missing, of", len(MEASURES), missing)
```

Output:

```text
first ICU stay only  A/101 label 0  C/103 label 0  E/106 label 1
every stay (E6)      A/101 label 0  C/103 label 0  C/104 label 1  E/106 label 1  F/108 label 0
74 features: age, male, creatinine_mean, creatinine_min, creatinine_max ... mbp_missing
age [18, 58, 90] male [1.0, 1.0, 0.0]
A heart_rate  mean  90.000   min  80.000   max 100.000   missing 0
A creatinine  mean   1.696   min   1.696   max   1.696   missing 0
A glucose     mean     nan   min     nan   max     nan   missing 1
A sbp         mean 112.000   min 112.000   max 112.000   missing 0
A temperature mean     nan   min     nan   max     nan   missing 1
measurements missing, of 18 {'A': 15, 'C': 18, 'E': 18}
```

What it shows:

- Three of the six patients are in. A is exactly 18 and C's first ICU stay lasted exactly 24 hours: both rules include their boundary. B is 17. D has no discharge location; the gate's `outcome_completeness` check measures how often that field is filled (section 2). F's first ICU stay lasted 10 hours, and the 48-hour stay months later doesn't take its place: `stay_rank` counts every ICU stay the patient has in this hospital's records before the rules apply, so a patient whose first stay fails a rule is left out altogether.
- C's first stay has label 0 although C died in hospital, because the death came on a later hospital stay and the label covers only the hospital stay that contains the ICU stay. In E6's cohort C's second stay is in, with label 1, and so is F's 48-hour stay; C then has two rows.
- eICU's "> 89" is 90 (section 1), so E's age is 90. `male` is 1 for OMOP's male concept and 0 otherwise, so a patient whose gender is unknown counts as not male.
- A's heart rate comes from the readings at 1 and 12 hours (80 and 100). The 150 at exactly 24 hours is outside the window, which ends just before hour 24. Creatinine is 1.696 mg/dL, as converted in section 1. The systolic pressure 112 came from eICU's cuff column; an arterial line's systolic pressure has the same concept and would be averaged with it.
- Glucose came in "mg%", a spelling `UNIT_CONVERSIONS` doesn't have, so OMOP kept its value with unit concept 0 (section 1) and the features leave it out: glucose counts as not measured. The temperature 98.6 lies outside 25 to 45 °C, so it is left out too, though it stays in OMOP, where the gate counts it. A hospital that records Fahrenheit and got past the gate would train with temperature missing for every patient.
- C (in this example) and E have no measurements at all and still get rows, with all 18 missing flags at 1. Section 4 fills missing values with the network's average after scaling, and the flags tell the model which values were filled.

**What it does not protect.**

- **It is not a privacy step, but it sets the privacy unit.** The cohort holds every included patient's row in full, inside the hospital. Because each patient has one row, DP-SGD's guarantee for a row is a guarantee for a patient (section 6). E6's cohort has a row per stay, so there DP protects each stay: a patient with three stays is protected only as three separate rows, a weaker guarantee for the patient ([docs/08](08-cohort-and-features.md#why-only-the-first-stay)).
- **"First" is per hospital.** Each hospital sees only its own records, so a patient treated at two hospitals has a row at each, and each hospital spends its ε on them: across k hospitals such a patient can lose up to k·ε ([docs/13](13-known-gaps.md#privacy-doc)). `harmonifl crosssite-check` counts these patients in real eICU, as one number.
- **The label trusts the discharge status.** The eICU path records a death only as a hospital stay whose discharge status is "Expired", dated at the hospital discharge (section 1), so a patient who dies after leaving hospital, at home or in a hospice, counts as a survivor. The cohort's rule checks the discharge location, not the status, so a stay with a location and no status is kept, as a survivor ([docs/13](13-known-gaps.md#model-and-evaluation)). A hospital that records only the deaths in its ICU gives its ward deaths label 0, which only the gate's network comparison catches (section 2).
- **It describes only patients still in the ICU at hour 24.** Patients who die or leave earlier are not in the cohort, so the model's risks say nothing about them, and the risk card waits for hour 24 (section 9). Labs and vitals from before ICU admission (eICU gives them negative offsets) aren't used either.
- **The features are a first-day summary.** The mean, minimum and maximum of 18 measurements, plus age and sex: no trends, treatments, diagnoses or reason for admission ([docs/13](13-known-gaps.md#model-and-evaluation)). A value with an unknown unit or outside the plausible range is dropped from the features, and if it was the measurement's only value the row shows the measurement as not taken; only the gate counts such values. The age is in whole years from the year of birth, with everyone over 89 at 90.

## 4. Federated learning: one model, trained where the rows are

**What it does.** It trains one model on every hospital's patients without moving their rows. Each hospital holds its cohort (section 3) in a `harmonifl.fl.Node`, which splits the patients into training, validation and test (60/20/20), takes the log of six skewed labs and scales every feature with the network's means and standard deviations, made from sums the hospitals add up (`harmonifl.fl.federated_normalization`). Then `harmonifl.fl.run` trains in rounds. In each round every hospital starts from the current model, trains for one pass over its own training patients (`harmonifl.fl.local_train`: plain SGD, or DP-SGD, section 6) and sends its change in the weights times its number of training patients, plus that number. Adding these up and dividing by the total patients gives the patient-weighted average of the hospitals' models: FedAvg. In the hierarchical mode the hospitals of a region do this among themselves, once or more per national round (`region_rounds`), and the nation averages the regions' models the same way. After every national round the federated validation loss, the patient-weighted mean of each hospital's log-loss on its validation patients, decides which round's model is kept. The intercept is then refitted on the validation patients (`harmonifl.fl.federated_recalibrate`) and each hospital scores its test patients (`harmonifl.fl.evaluate`). The four modes are the suite's first arms: `local` (E1, each hospital alone), `central` (E2, every row pooled: the yardstick, which a real network couldn't run), `flat` (E3, every hospital reports to the nation) and `hier` (E4 and every arm after it).

**Why.** One hospital rarely has enough patients: on the 15-hospital synthetic network of [docs/10](10-experiments-and-results.md), hospitals training alone averaged 0.65 AUROC and the worst scored 0.49. Pooling every row would fix that, and is what privacy law and data agreements rule out. Weighting by patients is what makes the average stand in for pooled training. With one gradient step on all of a hospital's training patients per round, FedAvg is gradient descent on the pooled data exactly, because the patient-weighted average of the hospitals' average gradients is the pooled average gradient. With batches of 32 each hospital takes several steps on its own patients before the average, and FedAvg only approximates it. The hierarchy follows how the network is organised: eICU's hospitals sit in four census regions ([docs/03](03-design-rationale.md)), and a region is the group for secure aggregation (section 5), so the regional aggregator sees only masked updates and the nation only regional sums. With one regional round per national round the hierarchy gives exactly the flat model; with more (HierFAVG, [docs/02](02-background-research.md)) a region's hospitals average among themselves more often than the nation combines. Scaling with the network's means and SDs makes a scaled value mean the same at every hospital, which each hospital's own means and SDs wouldn't. And every arm chooses its round and its learning rate by the same rule, so the arms compare fairly ([docs/10](10-experiments-and-results.md#protocol)).

**Read these**, in this order:

1. `harmonifl.fl.FLConfig`: a run's settings: `mode`, `model` (`logreg`, one linear layer with 74 weights and an intercept, or `mlp`, which the audits use), `rounds`, `region_rounds`, `local_epochs`, `batch_size`, `lr`, `secagg`, `min_k`, `thin_policy`, `dp` and `select_best`. `harmonifl.experiments.BASE` is the suite's: hierarchical, 20 rounds, batches of 32. E4 to E11 run 10 national rounds of 2 regional rounds, so each hospital trains 20 times, as in E3.
2. `harmonifl.fl.Node`: the split by patient, shuffled with a fixed seed; the log of the labs in `harmonifl.fl.LOG_KEYS`; `stats_contribution`, each feature's sum, sum of squares and count over the training patients; and `set_normalization`. Then `harmonifl.fl.federated_normalization`, which adds the contributions up group by group (by secure sum when the arm uses secure aggregation), turns the totals into the network's means and SDs, and has every hospital scale its rows: a missing value becomes 0, the network average, and every value is clipped to ±6 SDs.
3. `harmonifl.fl.make_groups`: who adds up with whom: everyone in one group (`flat`, `central`), each hospital alone (`local`) or one group per region (`hier`). A region with fewer than `min_k` hospitals is merged into the smallest other group by `harmonifl.secagg.merge_thin_groups`, unless `thin_policy` is `keep` (E9).
4. `harmonifl.fl.local_train`: one hospital's training from the current model: `local_epochs` passes over its training patients in batches of `batch_size`, by SGD at learning rate `lr`, or by DP-SGD through Opacus when `dp` is set (section 6). It returns the new weights.
5. `harmonifl.fl.run`: the rounds. In each group and regional round, each hospital sends `(w_i − w_g) × n_i` and `n_i`, and the group's model moves by the sum's first 75 numbers divided by its last (`_aggregate`, a secure sum when `secagg` is set). After its regional rounds each region hands on its model times its patients, and its patients; the nation's model is their sum divided by the total. `_federated_val_loss` scores every national round, and with `select_best` the best one is kept. `harmonifl.fl.RunResult` holds the weights, the round kept, the validation losses, the groups and, under DP, each hospital's ε.
6. After training, as `harmonifl.experiments.run_suite` does it for every arm: `harmonifl.experiments._tuned` runs the arm at each of the three learning rates in `harmonifl.experiments.LR_GRID` and keeps the one with the lowest federated validation loss; the DP arms try `harmonifl.experiments.DP_LR_GRID` on a public synthetic proxy network instead, so their ε covers one private run. `harmonifl.fl.federated_recalibrate` refits the intercept by Newton's method on sums of the validation patients' gradients and Hessians, and `harmonifl.fl.fold_recalibration` folds it into the model's intercept. `harmonifl.fl.local_intercepts` gives E10 and E11 each hospital's own intercept, kept on site. `harmonifl.fl.evaluate` scores every hospital's test patients with the released model and pools them; its worst-hospital AUROC counts only hospitals with at least 5 test deaths.
7. Over the network, `harmonifl.coordinator.run` runs the same rounds over HTTP. Each hospital node computes its update in `harmonifl.node_service.HospitalNode` (the `train` operation), and the validation loss comes as a secure sum over all the hospitals.

The tests are in `tests/test_privacy.py`: `test_hierarchy_with_one_regional_round_equals_flat`; `test_federated_recalibration_matches_pooled_fit_and_folds_into_model` and `test_intercept_only_recalibration_matches_observed_rate` for the recalibration; `test_site_intercepts_shrink_each_hospitals_calibration_gap` for the site intercepts; and `test_dp_arms_tune_on_proxy_and_train_once` for the tuning. `test_networked_federation_equals_in_process_simulator` in `tests/test_network.py` shows that without DP the networked model is the simulator's to within 1e-6. No test checks that FedAvg and the validation loss weight each hospital by its patients, or that the network's means and SDs are those of the pooled rows; the example below shows all three, and `test_study_guide_examples_print_what_it_shows` runs it.

**A tiny example.** Six synthetic hospitals in two regions of three, 114 to 292 cohort patients each, through sections 1 and 3. First the split and the normalisation; then one round of flat FedAvg done by hand, next to `fl.run`'s; then what weighting and the hierarchy give exactly; then four of the suite's arms, each choosing its learning rate as the suite does; and last the recalibration:

```python
import tempfile
from dataclasses import replace

import duckdb
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from harmonifl import cohort, experiments, fl, synth
from harmonifl.network import build_network
from harmonifl.vocab import Vocabulary

tables = synth.generate(synth.SynthConfig(seed=1, regions={"Midwest": 3, "West": 3}, n_unknown_region=0,
                                          stays_per_hospital=(150, 250)))
with tempfile.TemporaryDirectory() as tmp:
    infos = build_network(tables, tmp, fhir_regions=())
    frames = {}
    for i in infos:  # section 3's cohort, built inside each hospital
        con = duckdb.connect(i.db_path, read_only=True)
        frames[i.hospital_id] = cohort.build(con, Vocabulary())
        con.close()


def hospitals():  # fresh nodes for every run, as the suite makes them
    return [fl.Node(i, frames[i.hospital_id]) for i in infos]


nodes = hospitals()
print("hospital region  patients train val test test deaths")
for n in nodes:
    print(f"{n.id:9}{n.info.region:8}{len(frames[n.info.hospital_id]):>9}{n.n('train'):>6}{n.n('val'):>4}"
          f"{n.n('test'):>5}{int(n.y['test'].sum()):>12}")

# Normalisation: each region adds up its hospitals' sums; the network's mean and SD come from the totals
groups = fl.make_groups(nodes, fl.FLConfig())  # hierarchical with min_k=3: here one group per region
mean, std = fl.federated_normalization(nodes, groups, use_secagg=True)
pooled = np.concatenate([n.raw["train"] for n in nodes])  # every training row in one place, which nobody has
same = np.nanstd(pooled, 0) == 0  # features with one value for every training patient
print("network means equal those of all training rows pooled:", np.allclose(mean, np.nanmean(pooled, 0)),
      "| SDs too, where patients differ:", np.allclose(std[~same], np.nanstd(pooled, 0)[~same]))
print("the same for every training patient:", ", ".join(np.array(fl.FEATURES)[same]), "| SD", " ".join(f"{s:g}" for s in np.unique(std[same])))
f = len(fl.FEATURES)
for g, members in groups.items():  # the exact sums each region's secure sum hands on
    total = sum(n.stats_contribution() for n in members)
    missing = {k[:-8]: int(total[j]) for j, k in enumerate(fl.FEATURES) if k.endswith("_missing")}
    print(f"{g} sums: {int(total[2 * f])} training patients, {int(total[1])} male, 1 to 10 missing:",
          ", ".join(f"{k} {v}" for k, v in missing.items() if 0 < v < 11))

# Round 1 of flat FedAvg by hand, as fl.run does it
cfg = fl.FLConfig(mode="flat", rounds=1, select_best=False)
nodes = hospitals()
fl.federated_normalization(nodes, {"all": nodes}, use_secagg=False)
torch.manual_seed(cfg.seed)  # every hospital starts from the same model
w0 = parameters_to_vector(fl.make_model(cfg.model, f).parameters()).detach().numpy().astype(float)
sent = {}
for n in nodes:
    w_n = fl.local_train(n, w0, cfg, round_seed=fl._seed(cfg.seed, 0, 0, n.id))  # one epoch, batches of 32
    sent[n.id] = np.append((w_n - w0) * n.n(), n.n())  # what leaves the hospital
total = sum(sent.values())
w1 = w0 + total[:-1] / total[-1]
print("each hospital sends", len(sent["h001"]), "numbers, the last its training patients:",
      " ".join(str(int(v[-1])) for v in sent.values()), "| total", int(total[-1]))
print("the new model equals fl.run's after round 1:", np.allclose(w1, fl.run(hospitals(), cfg).weights))


def model(**kw):  # the model fl.run keeps after 5 rounds
    return fl.run(hospitals(), fl.FLConfig(rounds=5, **kw)).weights


full = {"batch_size": 10 ** 6, "lr": 1.0}  # one batch of every training patient: one gradient step a round
print("one full batch a round: flat FedAvg equals pooled training:",
      np.allclose(model(mode="flat", **full), model(mode="central", **full), atol=1e-6))
print("batches of 32:          flat FedAvg equals pooled training:",
      np.allclose(model(mode="flat"), model(mode="central"), atol=1e-6))
print("one regional round:     hierarchical equals flat:", np.allclose(model(mode="hier"), model(mode="flat"), atol=1e-6))
print("two regional rounds:    hierarchical equals flat:",
      np.allclose(model(mode="hier", region_rounds=2), model(mode="flat"), atol=1e-6))

# Four of the suite's arms, each choosing its learning rate as the suite does
base = experiments.BASE  # hierarchical, 20 rounds, batches of 32
arms = {"E1 each hospital alone": replace(base, mode="local"), "E2 all data pooled": replace(base, mode="central"),
        "E3 flat FedAvg": replace(base, mode="flat"),
        "E4 hierarchical": replace(base, rounds=base.rounds // 2, region_rounds=2)}
print("arm                     learning rate    kept round  test AUROC")
for name, arm in arms.items():
    res, ns, _, _ = experiments._tuned(infos, frames, arm, 0, True)
    kept = f"{res.best_round} of {arm.rounds}" if arm.mode != "local" else "per hospital"
    print(f"{name:24}{res.cfg.lr:>13}{kept:>14}{fl.evaluate(ns, res)['pooled']['auroc']:>12.3f}")
    if name == "E3 flat FedAvg":
        e3, e3_nodes = res, ns
print("E3's weights on the features that never vary are still their starting values:",
      np.array_equal(e3.weights[:-1][same], w0[:-1][same]))

y = np.concatenate([n.y["val"] for n in e3_nodes])
before = np.concatenate([fl.predict(e3.cfg.model, e3.weights, n.X["val"]) for n in e3_nodes])
print("E3's validation loss in its kept round is the log-loss of all validation patients pooled:",
      np.isclose(e3.history[e3.best_round - 1]["val_loss"], fl.bce(y, before)))

# After training: federated intercept recalibration on the validation patients
a, c = fl.federated_recalibrate(e3_nodes, e3)
after = np.concatenate([fl.predict(e3.cfg.model, fl.fold_recalibration(e3.cfg.model, e3.weights, a, c), n.X["val"])
                        for n in e3_nodes])
print(f"E3 on {len(y)} validation patients, {int(y.sum())} of whom died: predicted deaths {before.sum():.2f},"
      f" after recalibration {after.sum():.2f}")
```

Output:

```text
hospital region  patients train val test test deaths
h001     Midwest       136    82  27   27           2
h002     Midwest       187   113  37   37           2
h003     Midwest       114    69  23   22           2
h004     West          292   176  58   58           2
h005     West          122    74  24   24           2
h006     West          131    79  26   26           4
network means equal those of all training rows pooled: True | SDs too, where patients differ: True
the same for every training patient: heart_rate_missing, resp_rate_missing, spo2_missing, temperature_missing, sbp_missing, dbp_missing, mbp_missing | SD 1e-06
Midwest sums: 264 training patients, 154 male, 1 to 10 missing: bun 8, sodium 4, potassium 7, glucose 8
West sums: 329 training patients, 185 male, 1 to 10 missing: creatinine 9, bun 10, potassium 9, platelets 10
each hospital sends 76 numbers, the last its training patients: 82 113 69 176 74 79 | total 593
the new model equals fl.run's after round 1: True
one full batch a round: flat FedAvg equals pooled training: True
batches of 32:          flat FedAvg equals pooled training: False
one regional round:     hierarchical equals flat: True
two regional rounds:    hierarchical equals flat: False
arm                     learning rate    kept round  test AUROC
E1 each hospital alone            0.3  per hospital       0.591
E2 all data pooled                0.3       3 of 20       0.749
E3 flat FedAvg                    0.3      19 of 20       0.738
E4 hierarchical                   0.3      10 of 10       0.745
E3's weights on the features that never vary are still their starting values: True
E3's validation loss in its kept round is the log-loss of all validation patients pooled: True
E3 on 195 validation patients, 20 of whom died: predicted deaths 21.26, after recalibration 20.00
```

What it shows:

- Each hospital splits its own patients: 60% for training, 20% for validation, 20% for test. The test sets are small, 22 to 58 patients with 2 to 4 deaths each, too few for one hospital's AUROC to mean much. That is why `evaluate` leaves hospitals with fewer than 5 test deaths out of the worst-hospital AUROC (here, all six) and why the arms below are compared on the 194 test patients pooled.
- The network's means are those of the pooled training rows, and so are the SDs of every feature on which patients differ, though only each region's sums left the hospitals. Seven features have one value for every training patient: each vital's missing flag, because every synthetic patient has its vitals. Their SD is 0, and `federated_normalization` keeps 1e-6 for it. Its line `std[std < 1e-6] = 1.0` means to put 1 there instead, but the floor of 1e-12 it puts under each variance makes such an SD exactly 1e-6, so the line never applies. Scaled, these features are 0 for every training patient, so training without DP never moves their weights (the line about E3's weights; under DP only the noise moves them). A later patient without that vital, in validation, in test or at the bedside (`harmonifl.fl.score_frame`), would be scaled to the clip at 6 instead of to 1, and moved by six times a weight still at its random start. The synthetic generator records each vital hourly with 5% of readings missing, so no synthetic cohort patient lacks one (none on the `--small`, the 15-hospital demo or the 22-hospital network), and no reported number changes ([docs/13](13-known-gaps.md#model-and-evaluation), not fixed).
- Each region's sums are exact. The Midwest's give its 264 training patients, 154 of them male, and how many lack each measurement, among them 4 without sodium. Eight of these counts are between 1 and 10, below the 11 under which the project otherwise withholds a count (section 2). Nothing withholds them here ([docs/13](13-known-gaps.md#privacy-doc)).
- In round 1 every hospital sends 76 numbers: its 75 weight changes (74 features and the intercept) times its training patients, and that number. The sum's last number is the network's 593 training patients, and dividing the rest by it counts each hospital's change in proportion to its patients: h004's 176 count two and a half times as much as h003's 69. Done by hand, the round gives exactly `fl.run`'s first.
- With one batch of all its training patients, each hospital takes one gradient step a round, and FedAvg is gradient descent on the pooled data (E2 with the same full batches), to within rounding. With batches of 32 each hospital takes 3 to 6 steps on its own patients before the average, and the two differ. The hierarchy with one regional round is the flat model, for the same reason as the weighting: the nation's patient-weighted average of the regions' patient-weighted averages is the patient-weighted average of the hospitals. With two regional rounds a region's hospitals average among themselves twice before the nation combines, and the model differs.
- The hospitals alone (E1), each scoring its own test patients, rank the pooled test patients worst. Pooled (E2), flat (E3) and hierarchical (E4) training are close, and on one seed with 194 test patients and 14 deaths the differences between them mean little; [docs/10](10-experiments-and-results.md) has these arms on a 15-hospital synthetic network over 3 seeds. Every arm here chose 0.3 from `LR_GRID`. E2 takes 19 steps a round over all 593 training patients, so its validation loss is lowest after round 3; E3's is lowest after round 19 of 20, and E4's after its last. E3's validation loss for the round it kept is the log-loss of all 195 validation patients pooled: the patient-weighted mean of the hospitals' losses is the pooled mean.
- The recalibration moves only the intercept, until the validation patients' predicted deaths add up to the 20 who died. It changes no AUROC: adding the same number to every patient's logit keeps their order.

**What it does not protect.**

- **Federated learning keeps the rows in, not what they say.** In E3 and E4 the aggregator sees every hospital's 76 numbers, so it learns each hospital's exact number of training patients and an update computed from its patients. The gradient-inversion probe in `harmonifl.audit.inversion` (section 7) rebuilds a patient's features exactly from that patient's gradient, and from a hospital's whole update, or even a regional secure sum, still comes closer to a real patient than a random guess: cosine similarity 1.000, 0.719 and 0.504, against 0.234 at random ([docs/09](09-privacy.md#audits-audit)). Secure aggregation (section 5) hides each hospital's update in its region's sum; only DP-SGD (section 6) limits what the updates, the sums and the released model tell about any one patient. E1 to E5 use no DP, so nothing bounds what their models give away.
- **The sums that leave are exact.** Under secure aggregation a region's sum still gives its total of training patients, and the nation gets each region's model. The normalisation sums give each region's numbers of training patients, of male patients and of patients missing each measurement, without noise (the ledger says so): eight of those counts are under 11 in the example, and one on the 15-hospital demo network. A measurement that only one training patient in a region had would hand on that patient's own values. Recorded in [docs/13](13-known-gaps.md#privacy-doc), not fixed.
- **Validation patients are used without noise.** Every arm, the DP ones too, chooses its round on the federated validation loss, the non-private arms their learning rate as well, and the recalibration is fitted on validation sums. None of this is under DP, so ε covers the training patients only ([docs/13](13-known-gaps.md#privacy-doc)). Over the network the coordinator also learns the network's validation loss after every round, and the number of validation patients.
- **One model for the network, weighted by patients.** Every average counts a hospital by its patients, so the model fits the network's patients as a whole, which the largest hospitals dominate. A hospital whose patients differ gets a model calibrated for the network, not for itself. E10 and E11 let each hospital shift the intercept to its own baseline, on site (`local_intercepts`), and E13 measures what DP costs each hospital ([docs/21](21-calibration-study.md)).
- **Every hospital is trusted to train as agreed.** Nothing checks that an update came from the hospital's own patients or from the agreed training. A hospital can send any 76 numbers and move the shared model, and under secure aggregation nobody can tell which hospital did. There is no robust aggregation; malicious or poisoning hospitals are outside the threat model ([docs/03](03-design-rationale.md#threat-model)).
- **In the simulator, "sends" is a function call.** One program holds every hospital's rows, so the walls between hospitals, regions and the nation are only in the code's structure. Over the network each hospital is its own process behind its own API ([docs/17](17-networked-federation.md)), so far on one machine and on synthetic data ([docs/13](13-known-gaps.md#system-and-deployment)).

## 5. Secure aggregation: the sum, without any one hospital's vector

**What it does.** It lets an aggregator add up a group of hospitals' vectors without seeing any one of them. For each sum, every hospital in the group makes fresh key pairs. Each pair of hospitals turns its keys into one shared stream of random numbers, the mask: the hospital with the lower id adds it to its vector and the other subtracts it. The vectors the aggregator receives look like random numbers, but when it adds them up the masks cancel and the exact sum is left. Values travel as fixed-point whole numbers modulo 2^64, so the masks cancel exactly. On top of that, each hospital adds a mask of its own from a random seed and gives every other member a Shamir share of its mask key and of its seed, so that if some hospitals vanish partway through, the rest can still finish the sum: double masking, after Bonawitz et al. (CCS 2017), simplified ([docs/09](09-privacy.md#secure-aggregation-secaggpy)). One sum covers one group: a region of the hierarchy (section 4), or regions merged until each has at least `min_k` hospitals (3). The quality gate's two network totals always go through it (section 2). In training, E5 and the later arms that train together (E6 to E11) use it for each round's updates and for the normalisation and recalibration sums, while E3 and E4 add in plain view, so E5 against E4 shows what it costs. Over HTTP the coordinator uses it for every sum, the validation loss included.

**Why.** In E3 and E4 the aggregator sees every hospital's 76 numbers, and one hospital's update says a lot about its patients: the gradient-inversion probe gets 0.719 cosine similarity to a real patient from one hospital's update, against 0.504 from a regional secure sum and 0.234 for a random guess ([docs/09](09-privacy.md#audits-audit)). FedAvg needs only the sum of the updates, so nobody needs to see one. Masks that cancel give the aggregator that sum with no trusted party and no key that opens any one hospital's vector, at the cost of a key agreement and a stream of random numbers per pair of hospitals. The arithmetic is modulo 2^64 because a mask drawn uniformly from all 2^64 values makes the masked value uniform too, whatever the input, as with a one-time pad; floating-point numbers can't wrap round like that, and their rounding would leave the masks not quite cancelled. The rest of the machinery is for hospitals that drop out partway through. With pairwise masks alone, a hospital that vanished after the key round would leave its masks in everyone else's vectors, and the sum could never be finished; its Shamir shares let the others rebuild its key and remove those masks. Once the aggregator holds a hospital's key, though, it could also strip that hospital's own vector if it turned up late, which is why each hospital adds a self-mask and why no member ever reveals shares of both a hospital's key and its seed. The threshold t is a majority of the group, so at most n − t may drop, and no two separate sets of t members exist: an aggregator that told some members a hospital had dropped and others that it hadn't still couldn't collect t shares of both its secrets (that takes 2t > n members). Each sum covers one region because the hierarchy groups hospitals by region: the regional aggregator handles only masked vectors and hands on only the region's sum. A group needs at least 3 hospitals because a sum over one hospital is that hospital's vector, and over two, either hospital together with the aggregator has the other's. The synthetic networks copy eICU's region proportions, where the Northeast is thin (`harmonifl.synth.EICU_REGION_COUNTS`: 15 hospitals against the Midwest's 70), so thin regions are merged.

**Read these**, in this order:

1. `harmonifl.secagg.encode` and `harmonifl.secagg.decode`: each value times 2^24, rounded to a whole number and kept modulo 2^64, and back. A value of 2^30 or more is refused (`MAX_ABS`), so a sum of up to 256 hospitals still fits.
2. `harmonifl.secagg.pairwise_masks`: for each other member, an X25519 key agreement, HKDF with the sum's context and the pair's ids, and `harmonifl.secagg.prg`, which stretches the result into a ChaCha20 stream of 64-bit numbers; added when the hospital's id is the lower of the pair, subtracted otherwise. `harmonifl.secagg.self_mask` is the same kind of stream from the hospital's own seed.
3. `harmonifl.secagg.Client`: one hospital's side of one sum: a mask key pair, a seed and a second key pair for sealing shares. `shares` splits the mask key and the seed into t-of-n shares with `harmonifl.secagg.shamir_split` (over the prime 2^521 − 1); `masked_input` adds the pairwise masks and `double_masked_input` the self-mask too; `reveal` gives the hospital's share of every survivor's seed and of every dropped member's key, and refuses fewer than t survivors, or the other kind of share for a member it has already answered for. `sealed_shares` and `receive` encrypt each share to the member that will hold it (ChaCha20-Poly1305), for HTTP, where shares travel through the coordinator.
4. `harmonifl.secagg.secure_sum`: a whole round in process, as the simulator runs it. The threshold t is a majority of the group and never below `min_k`; a group smaller than `min_k`, or fewer than t survivors, raises `harmonifl.secagg.ThinGroupError`. The aggregator's part is `harmonifl.secagg.unmask`: it rebuilds seeds and keys with `harmonifl.secagg.shamir_combine`, subtracts the survivors' self-masks and adds the masks the dropped hospitals would have added, which cancels the ones the survivors added for them.
5. `harmonifl.secagg.merge_thin_groups`: merges the thinnest group into the smallest other until each has at least `min_k` hospitals. `harmonifl.fl.make_groups` calls it, unless `thin_policy` is `keep` (E9).
6. The callers: `harmonifl.fl.run`, through `_aggregate`, for every regional round when `secagg` is `regional`; `harmonifl.fl.federated_normalization` and `harmonifl.fl.federated_recalibrate` for their sums, with `min_k=1`; and `harmonifl.dq.network_reference` for the gate's totals. The national tier adds the regions' sums in plain view. `FLConfig`'s comment also lists `secagg="all"`, which `fl.run` treats exactly as `regional`; no arm uses it.
7. Over HTTP, `harmonifl.coordinator.secure_sum` runs the same round as four calls per node (key, shares, contribute, reveal), answered by `harmonifl.node_service.HospitalNode.secagg_key`, `secagg_shares`, `secagg_contribute` and `secagg_reveal`. A node makes fresh keys for every context and refuses a context it has used, a threshold that isn't a majority, and a group or a set of survivors smaller than its policy's `min_secagg_k` ([docs/17](17-networked-federation.md#secure-aggregation-over-http)).

The tests are in `tests/test_privacy.py`: `test_secagg_sum_is_exact_and_masks_hide_inputs`, `test_secagg_recovers_exact_sum_after_dropouts`, `test_secagg_refuses_when_fewer_than_threshold_survive`, `test_secagg_late_vector_of_dropped_hospital_stays_hidden` and `test_sealed_shares_open_only_for_their_holder`, plus two randomised ones over every group size from 1 to 24 (`test_secagg_random_rounds_equal_the_plain_sum`, `test_secagg_random_masked_vectors_hide_their_inputs`). Over HTTP, in `tests/test_network.py`: `test_secure_sum_over_http_survives_a_node_killed_mid_round` and `test_nodes_refuse_reused_contexts_small_groups_and_bad_tokens`. No test checks `merge_thin_groups` on its own; the example below runs it on the demo network's regions, and `test_study_guide_examples_print_what_it_shows` runs the example.

**A tiny example.** Made-up vectors in the shape of a training round's (section 4), cut to two weights: each weight's change times the hospital's training patients, then that number of patients. First the fixed point and the pairwise masks by hand; then whole rounds with `secure_sum`, with hospitals dropping out; then the groups the demo network's regions make; and last, three things the sum doesn't hide:

```python
import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from harmonifl import secagg

# What three hospitals of one region send in a training round (section 4), cut to two weights:
# each weight's change times the hospital's training patients, then that number of patients
x = {"h001": np.array([1.5, -2.0, 82.0]), "h002": np.array([0.25, 3.0, 113.0]),
     "h003": np.array([-0.75, 0.5, 69.0])}
print("plain sum:", sum(x.values()).tolist())

# Fixed point: each value times 2**24, rounded to a whole number, modulo 2**64
print("h001 encoded:", secagg.encode(x["h001"]).tolist())
tenth = secagg.encode(np.array([0.1]))
print("0.1 encoded:", tenth.tolist(), "decoded:", secagg.decode(tenth).tolist())

# Pairwise masks: each pair of hospitals derives one mask; the lower id adds it, the higher id subtracts it
ctx = b"r0|t0|West"  # every sum gets its own context and fresh keys
clients = {h: secagg.Client(h) for h in x}
public = {h: c.public_key for h, c in clients.items()}  # the key round: every member gets every public key
masked = {h: clients[h].masked_input(x[h], public, ctx) for h in x}  # what each hospital sends
total = np.sum(list(masked.values()), axis=0, dtype=np.uint64)  # what the aggregator adds, modulo 2**64
print("sum of the masked vectors, decoded:", secagg.decode(total).tolist())
print("any masked value equal to its input:", any((masked[h] == secagg.encode(x[h])).any() for h in x))

# The whole round with double masking, as fl.run and dq.network_reference call it
print("secure_sum:", secagg.secure_sum(x, ctx, min_k=3).tolist())
x5 = x | {"h004": np.array([2.0, 0.0, 176.0]), "h005": np.array([-1.0, 1.0, 74.0])}
for group, gone in ((x5, ["h004"]), (x5, ["h004", "h005"]), (x5, ["h003", "h004", "h005"]), (x, ["h003"])):
    try:
        result = secagg.secure_sum(group, ctx, min_k=3, dropouts=gone).tolist()
    except secagg.ThinGroupError as refused:
        result = f"refused ({refused})"
    print(f"{len(group)} hospitals, {', '.join(gone)} gone after the key round: {result}")

# Groups: the demo network's regions, the thinnest merged into the smallest other until each has min_k = 3
demo = {"Midwest": 5, "South": 4, "West": 3, "Northeast": 2, "Unassigned": 1}
for g, members in secagg.merge_thin_groups({r: [r] * n for r, n in demo.items()}, 3).items():
    t = max(len(members) // 2 + 1, 3)
    print(f"{g:21}{len(members)} hospitals, t = {t}: up to {len(members) - t} may drop")

# What the sum doesn't hide
total = secagg.secure_sum(x, ctx, min_k=3)
print("the sum minus h002's and h003's own vectors:", (total - x["h002"] - x["h003"]).tolist())
print("a 'sum' over one hospital:", secagg.secure_sum({"h001": x["h001"]}, ctx, min_k=1).tolist())

# A coordinator that cheats: it gives h001 encryption keys of its own in place of h002's and h003's
victim, peers = secagg.Client("h001"), {h: secagg.Client(h) for h in ("h002", "h003")}
fakes = {h: secagg.Client(h) for h in peers}  # the coordinator's, under the peers' names
sealed = victim.sealed_shares({"h001": victim.enc_key} | {h: f.enc_key for h, f in fakes.items()}, 2, ctx)
for h, f in fakes.items():
    f.receive("h001", victim.enc_key, sealed[h], ctx)  # opens the share h001 sealed for h
held = [f.held["h001"] for f in fakes.values()]  # (x, share of the mask key, share of the seed)
key = X25519PrivateKey.from_private_bytes(secagg.shamir_combine({i: k for i, k, _ in held}))
seed = secagg.shamir_combine({i: s for i, _, s in held})
keys = {"h001": victim.public_key} | {h: p.public_key for h, p in peers.items()}
sent = victim.double_masked_input(x["h001"], keys, ctx)
bare = sent - secagg.pairwise_masks(key, "h001", keys, ctx, 3) - secagg.self_mask(seed, ctx, 3)
print("h001's vector, unmasked by a cheating coordinator:", secagg.decode(bare).tolist())
```

Output:

```text
plain sum: [1.0, 1.5, 264.0]
h001 encoded: [25165824, 18446744073675997184, 1375731712]
0.1 encoded: [1677722] decoded: [0.10000002384185791]
sum of the masked vectors, decoded: [1.0, 1.5, 264.0]
any masked value equal to its input: False
secure_sum: [1.0, 1.5, 264.0]
5 hospitals, h004 gone after the key round: [0.0, 2.5, 338.0]
5 hospitals, h004, h005 gone after the key round: [1.0, 1.5, 264.0]
5 hospitals, h003, h004, h005 gone after the key round: refused (2 survivors < threshold t=3)
3 hospitals, h003 gone after the key round: refused (2 survivors < threshold t=3)
Midwest              5 hospitals, t = 3: up to 2 may drop
South                4 hospitals, t = 3: up to 1 may drop
West                 3 hospitals, t = 3: up to 0 may drop
Northeast+Unassigned 3 hospitals, t = 3: up to 0 may drop
the sum minus h002's and h003's own vectors: [1.5, -2.0, 82.0]
a 'sum' over one hospital: [1.5, -2.0, 82.0]
h001's vector, unmasked by a cheating coordinator: [1.5, -2.0, 82.0]
```

What it shows:

- The fixed point is each value times 2^24 (16,777,216) as a whole number: 1.5 becomes 25,165,824 and 82 becomes 1,375,731,712. A negative value wraps round: −2.0 is 2^64 − 33,554,432. 0.1 has no exact fixed-point form and comes back 2.4e-8 too large; no value moves by more than 2^-25 (3e-8), which is why E5 differs from E4 only by rounding ([docs/09](09-privacy.md#secure-aggregation-secaggpy)).
- Each masked vector is the hospital's encoded values plus the masks it shares with the other two, so it reads as three random 64-bit numbers, none of them the hospital's own. Their sum is the plain sum, exactly: h001 added the mask it shares with h002 and h002 subtracted it, and so on for each pair. Every input here has an exact fixed-point form, so not even rounding is left.
- `secure_sum` runs the whole round, self-masks and Shamir shares included, and gives the same sum. With five hospitals and `min_k` = 3, t is 3: after the key round one or two may vanish and the others' sum is still exact; with a third gone the round is refused. In a group of three, t is 3 and none may vanish. The context names the sum (`fl.run` uses the round, the regional round and the group). In process every call makes fresh keys anyway, and over HTTP a node refuses a context it has seen, so no mask is used twice.
- On the 15-hospital demo network the hospital with no region (`Unassigned`) joins the Northeast's two, the thinnest group merged into the smallest other, so every group has at least 3. How many may drop depends on the group: two of the Midwest's five, none in a group of three. Over HTTP the threshold is a majority of the nodes that sent keys, and each node's `min_secagg_k` (3 by default) refuses to help unmask a smaller sum, which gives the same numbers.
- The last three lines are what the sum doesn't hide (below).

**What it does not protect.**

- **The sum itself.** Secure aggregation hides who sent what, not the total. The aggregator gets each group's sum exactly: in a training round the region's weight changes and its number of training patients (264 in the example), in the normalisation sums exact counts of patients (section 4), in the gate's totals counts that the shared ratios give back (section 2). It adds no noise; under DP the only noise in the sum is what each hospital's DP-SGD put in its own update (section 6). And whoever knows all the inputs but one knows that one: the aggregator, with h002's and h003's vectors, has h001's. Hospitals working with the aggregator are outside the threat model ([docs/09](09-privacy.md#threat-model-and-limits)).
- **The regions' sums are in plain view.** The national tier adds the regions' sums without masks, so the nation sees each region's model and its number of training patients. Over HTTP one coordinator runs every region's sums and the national step, so it holds every region's sum. While it follows the protocol, it holds no one hospital's vector unless a group has only that hospital (next item).
- **Small groups.** It protects only as many hospitals as are in the sum, and a sum over one hospital is that hospital's vector, as the example shows. `min_k` keeps that out of training, but the normalisation and recalibration sums call `secure_sum` with `min_k=1`, and so does training under `thin_policy="keep"`. With the default merge every group has at least `min_k` hospitals unless the whole network has fewer, so this happens in E9's `keep` arm: on the demo network, with `min_k` = 4, the hospital with no region is a group of its own there, and its updates and its normalisation sums reach the aggregator exactly; the run lists it among its thin groups. If the hospitals have policy files (`harmonifl policy init`), each one's `min_secagg_k`, 3 by default, leaves it and the Northeast's two out of that arm instead ([docs/18](18-policy-and-query.md)), and over HTTP a node refuses such a group itself.
- **A coordinator that cheats.** The threat model is an honest-but-curious aggregator: one that follows the protocol and only studies what it holds. Over HTTP every node's public keys reach the other nodes through the coordinator, and nodes never talk to each other, so a node can't tell its peers' keys from keys the coordinator made. It checks the threshold and the size of the group, not who the members are. A coordinator that gave one node encryption keys of its own in place of its peers' could open the shares the node sealed for them, rebuild its mask key and its seed, and remove every mask from its vector, as the example's last line does to h001. One that listed members of its own making would hold their shares the same way. Each member signing its keys for each sum with the key of its hospital certificate, checked by every other member, would stop both; it hasn't been done ([docs/13](13-known-gaps.md#privacy-doc), [docs/17](17-networked-federation.md#limits)). Mutual TLS doesn't help here: it protects what travels between a node and the coordinator from everyone but the coordinator.
- **What a hospital puts in.** The aggregator can't look inside a masked vector, so it can't check one: a hospital can send any values below 2^30, and nobody can tell which hospital did (section 4). Malicious hospitals are outside the threat model ([docs/03](03-design-rationale.md#threat-model)).

## 6. Differential privacy: a bound on what any one patient can change

**What it does.** Inside each hospital, it trains with DP-SGD instead of plain SGD (section 4), through Opacus, so that what is computed from the hospital's training patients (its updates, every sum they go into and the released model) says little about whether any one of them was there. At every step each training patient joins the batch independently with probability q (Poisson sampling). Each patient's gradient, over all 75 weights together, is scaled down to a length of at most C = 1 (`max_grad_norm`); the clipped gradients are summed; Gaussian noise with standard deviation σ·C is added to every coordinate of the sum; and the result is divided by the expected batch size before the step. Before training, each hospital chooses its own noise multiplier σ so that the steps it plans to take, at its rate q, reach the target ε at δ = 10⁻⁵ under the Rényi DP (RDP) accountant; after training, the accountant gives the ε it actually spent, from σ, q and the steps it took. The suite's DP arms are E6 (every stay), E7 at ε = 1, 3 and 8, E9 at ε = 3 and E11 (E7 at ε = 3 with site intercepts), and E13 has its own ([docs/21](21-calibration-study.md)). On a hospital node the batches and the noise come from the operating system's cryptographic generator; in the simulator they come from torch's generator, seeded with the run's seed, so that every number can be reproduced.

**Why.** Secure aggregation (section 5) hides one hospital's update inside its region's sum, but the sums and the models are still exact functions of the patients, and they leak. From a regional secure sum the gradient-inversion probe still comes closer to a real patient than a random guess (cosine similarity 0.504 against 0.234), and without DP a membership-inference attack (LiRA) tells training patients from others somewhat better than chance (AUC 0.577, against 0.492 at ε = 3) ([docs/09](09-privacy.md#audits-audit)). DP bounds what anything computed from a hospital's training patients can reveal about any one of them, whoever looks: the regional aggregator, the coordinator, or anyone who later queries the released model. Each piece has a job. Clipping limits how far one patient can move a step to C, whatever that patient's values. Noise on the scale of that largest move hides whether the patient was in the batch at all. Poisson sampling puts each patient in only a share q of the steps, which the accountant counts in the patient's favour. And the accountant adds up what every step gives away into one (ε, δ) for the whole run. The noise goes in inside the hospital, before anything leaves, so the guarantee doesn't rest on any aggregator, and section 3's one row per patient makes it a guarantee per patient. DP also assumes that nobody can predict the noise: noise drawn from the run's seed, which the coordinator chooses, could be regenerated and subtracted, so a node draws its own. The price: on the 15-hospital synthetic network over 3 seeds, E7 at ε = 3 ranks patients at 0.698 AUROC against 0.729 for E5, the same training without DP ([docs/10](10-experiments-and-results.md)), and E13 finds the larger cost in calibration, caused mostly by the clipping ([docs/21](21-calibration-study.md)).

**Read these**, in this order:

1. `harmonifl.dp.DPConfig`: a run's target `epsilon` per hospital for the whole run (3 by default), `delta` (10⁻⁵), `max_grad_norm`, the clip C (1.0), and `noise_multiplier`, which sets σ instead of calibrating it: 0 for the audits' no-noise runs and E13's clipping-only arm.
2. `harmonifl.dp.steps_per_epoch` and `harmonifl.dp.sample_rate`: a hospital with n training patients and batches of B takes ⌈n/B⌉ steps an epoch, each at q = 1/⌈n/B⌉, the rate Opacus gives a data loader with that batch size. `harmonifl.dp.noise_for_target` asks Opacus' `get_noise_multiplier` for a σ whose ε over the planned steps is at most the target and within 0.01 of it; `harmonifl.dp.epsilon_spent` asks Opacus' RDP accountant for the ε of a σ, a q and a number of steps.
3. `harmonifl.fl._setup_dp`, called before the first round: each hospital's q, its planned steps (`rounds` × `region_rounds` × `local_epochs` × its steps per epoch) and its σ; it also sets the hospital's count of steps to 0. `harmonifl.fl.local_train` with `dp` set: Opacus' `PrivacyEngine.make_private`, with Poisson sampling, wraps the model, the optimizer and the data, and every step adds 1 to the count, an empty batch too. `harmonifl.fl._epsilons`: each hospital's ε from its σ, q and the steps it took.
4. On a hospital node, `harmonifl.node_service.HospitalNode.setup_training` runs `_setup_dp` on the config the coordinator sends. The `train` operation first calls `harmonifl.policy.Policy.check_training`, which refuses training without DP when the hospital's policy requires DP, and a target ε above its `max_training_epsilon`; then it calls `local_train` with no seed, so `harmonifl.dp.OSPoissonLoader` draws the batches and `harmonifl.dp.OSNoiseDPOptimizer` the noise, through `harmonifl.dp.os_gaussian`, both from the operating system ([docs/09](09-privacy.md#patient-level-differential-privacy-dppy-flpy)). `harmonifl.node_service.HospitalNode.epsilon`, behind `/train/epsilon`, gives the ε spent and records it in the node's ledger.
5. In the suite, `harmonifl.experiments.run_suite` builds the DP arms, and `harmonifl.experiments._tuned` has them choose their learning rate from `harmonifl.experiments.DP_LR_GRID` on a public synthetic proxy network and then train once on the real hospitals, so the ε reported covers the one private run; three learning rates tried on the real patients could cost up to three times as much. `harmonifl.experiments._log_release` records each DP model in the ledger with every hospital's ε, δ, the smallest and largest σ, C and the most steps (section 8). E13's arms, the clipping-only control among them, are built by `harmonifl.calstudy.make_arms`.

The tests are in `tests/test_privacy.py`: `test_dp_hits_target_epsilon`, `test_node_dp_noise_has_the_size_of_opacus_noise`, `test_os_gaussian_is_normal_and_comes_only_from_the_os`, `test_os_poisson_loader_keeps_opacus_batches_and_never_exceeds_its_rate` and `test_dp_arms_tune_on_proxy_and_train_once`; `test_dp_sgd_clips_each_patient_at_the_arms_clip_norm` in `tests/test_calstudy.py`; and over HTTP, in `tests/test_network.py`, `test_node_draws_dp_sampling_and_noise_from_fresh_randomness`, `test_node_dp_randomness_comes_only_from_the_os`, `test_node_policy_refuses_training_above_its_epsilon` and `test_networked_federation_equals_in_process_simulator`, which under DP checks that each node's ε is the simulator's. No test checks a DP-SGD step against its formula, which patients the clipping holds back, or what a node accepts in a coordinator's config; the example below shows all three, and `test_study_guide_examples_print_what_it_shows` runs it.

**A tiny example.** Section 4's six hospitals. First each hospital's σ under E7's plan; then one DP-SGD step done by hand, next to Opacus'; then E7 at ε = 3 in the simulator, and whom the clipping holds back in its model; then the same training request twice; and last, the three Midwest hospitals as nodes behind their own API, under policies that require DP and allow at most ε = 3, given configs by a coordinator:

```python
import tempfile
from dataclasses import replace

import duckdb
import numpy as np
import torch
from fastapi.testclient import TestClient
from torch.nn.utils import parameters_to_vector

from harmonifl import cohort, coordinator, dp, experiments, fl, synth
from harmonifl.network import build_network
from harmonifl.node_service import HospitalNode, cfg_to_dict, create_app
from harmonifl.policy import Policy
from harmonifl.vocab import Vocabulary

work = tempfile.TemporaryDirectory()  # the hospitals' databases and the nodes' ledgers, removed at the end
tables = synth.generate(synth.SynthConfig(seed=1, regions={"Midwest": 3, "West": 3}, n_unknown_region=0,
                                          stays_per_hospital=(150, 250)))  # section 4's six hospitals
infos = build_network(tables, work.name, fhir_regions=())
frames = {}
for i in infos:
    con = duckdb.connect(i.db_path, read_only=True)
    frames[i.hospital_id] = cohort.build(con, Vocabulary())
    con.close()
nodes = [fl.Node(i, frames[i.hospital_id]) for i in infos]
mean, std = fl.federated_normalization(nodes, fl.make_groups(nodes, fl.FLConfig()), use_secagg=False)

# E7's plan, as the suite builds it: 10 national rounds of 2 regional rounds, one epoch each, batches of 32
base = experiments.BASE
e7 = replace(base, secagg="regional", rounds=base.rounds // 2, region_rounds=2, lr=experiments.DP_LR,
             dp=dp.DPConfig(3.0))
print(f"{'hospital':9}{'train':>5}{'q':>6}{'steps':>7}{'sigma at eps = 1':>18}{'3':>6}{'8':>6}{'batch':>7}"
      f"{'noise SD at eps = 3':>21}")
for n in nodes:
    q = dp.sample_rate(n.n(), e7.batch_size)
    steps = e7.rounds * e7.region_rounds * e7.local_epochs * dp.steps_per_epoch(n.n(), e7.batch_size)
    sigma = [dp.noise_for_target(dp.DPConfig(e), q, steps) for e in (1.0, 3.0, 8.0)]
    batch = int(n.n() * q)  # Opacus' expected batch size
    rate = f"1/{round(1 / q)}"
    print(f"{n.id:9}{n.n():>5}{rate:>6}{steps:>7}{sigma[0]:>18.2f}{sigma[1]:>6.2f}{sigma[2]:>6.2f}{batch:>7}"
          f"{sigma[1] * e7.dp.max_grad_norm / batch:>21.3f}")

# One DP-SGD step by hand: every patient in the batch (q = 1) and no noise, so the step is exact
n = nodes[3]  # h004
torch.manual_seed(0)
w0 = parameters_to_vector(fl.make_model("logreg", len(fl.FEATURES)).parameters()).detach().numpy().astype(float)
one = fl.FLConfig(mode="flat", lr=0.5, batch_size=10 ** 6, dp=dp.DPConfig(noise_multiplier=0.0))
fl._setup_dp([n], one)  # sigma 0
X = np.hstack([n.X["train"].numpy(), np.ones((n.n(), 1))])  # 74 features and a 1 for the intercept
g = (1 / (1 + np.exp(-X @ w0)) - n.y["train"])[:, None] * X  # each patient's gradient of its log-loss
norm = np.linalg.norm(g, axis=1)
clipped = g * np.minimum(1, one.dp.max_grad_norm / (norm + 1e-6))[:, None]  # as Opacus clips
step = w0 - one.lr * clipped.sum(0) / n.n()  # summed, noise added (none here), over the expected batch
print("the step by hand equals fl.local_train's:", np.allclose(step, fl.local_train(n, w0, one, round_seed=0)))
print(f"gradients longer than C = 1 before training: {(norm > 1).sum()} of {n.n()}, median {np.median(norm):.2f}")

# E7 at eps = 3 in the simulator: each hospital's epsilon from its accountant, and whom the clipping holds back
res = fl.run(nodes, e7)
print("E7, epsilon spent:", " ".join(f"{h} {e:.4f}" for h, e in res.epsilons.items()))
y = np.concatenate([m.y["train"] for m in nodes])
X = np.hstack([np.concatenate([m.X["train"].numpy() for m in nodes]), np.ones((len(y), 1))])
norm = np.linalg.norm((1 / (1 + np.exp(-X @ res.weights)) - y)[:, None] * X, axis=1)
print(f"E7's model, gradients longer than C: {(norm[y == 1] > 1).sum()} of {int(y.sum())} deaths,"
      f" {(norm[y == 0] > 1).sum()} of {int((y == 0).sum())} survivors")

# The same training request twice: the simulator seeds torch with the run's seed; a hospital node uses the OS
same = [np.array_equal(fl.local_train(n, w0, e7, s), fl.local_train(n, w0, e7, s)) for s in (7, None)]
print(f"the same request twice gives the same update: simulator {same[0]}, hospital node {same[1]}")

# The three Midwest hospitals as nodes, under policies that require DP and allow at most eps = 3
hospitals = {}
for i in infos[:3]:
    policy = Policy(hospital_id=str(i.hospital_id), require_dp_training=True, max_training_epsilon=3.0)
    hospitals[f"h{i.hospital_id:03d}"] = HospitalNode(i, policy, f"{work.name}/h{i.hospital_id}.ledger.jsonl")
api = {h: coordinator.NodeClient(TestClient(create_app(node))) for h, node in hospitals.items()}
for c in api.values():
    c.post("/normalize", {"mean": mean.tolist(), "std": std.tolist()})


def study(cfg, requests):  # what a coordinator sends: a config, then training requests
    for c in api.values():
        c.post("/train/setup", {"cfg": cfg_to_dict(cfg)})
    try:
        for r in range(requests):
            coordinator.secure_sum(api, "train", f"r{r}", {"weights": w0.tolist(), "round": r, "tau": 0})
    except coordinator.NodeRefused as refused:
        return f"refused {refused}"
    return (f"sigma {' '.join(f'{h.node.sigma:.2f}' for h in hospitals.values())}, epsilon spent "
            + " ".join(f"{h.epsilon():.2f}" for h in hospitals.values()))  # each node's own accountant


print(f"{'as planned, eps = 3:':44}{study(e7, 20)}")
print(f"{'claims eps = 8:':44}{study(replace(e7, dp=dp.DPConfig(8.0)), 1)}")
print(f"{'claims eps = 1 with noise multiplier 0:':44}"
      f"{study(replace(e7, dp=dp.DPConfig(1.0, noise_multiplier=0.0)), 1)}")
print(f"{'claims eps = 1 at delta = 0.5:':44}{study(replace(e7, dp=dp.DPConfig(1.0, delta=0.5)), 20)}")
print(f"{'  the same noise and steps at delta = 1e-5:':44}" + " ".join(
    f"{dp.epsilon_spent(h.node.sigma, dp.sample_rate(h.node.n(), e7.batch_size), h.node.steps, 1e-5):.2f}"
    for h in hospitals.values()))
print(f"{'claims eps = 1 for 1 round, asks 20 times:':44}"
      f"{study(replace(e7, rounds=1, region_rounds=1, dp=dp.DPConfig(1.0)), 20)}")
print(f"{'then a new setup:':44}{study(e7, 0)}")
work.cleanup()
```

Output:

```text
hospital train     q  steps  sigma at eps = 1     3     8  batch  noise SD at eps = 3
h001        82   1/3     60             10.70  4.07  1.88     27                0.151
h002       113   1/4     80              9.30  3.55  1.67     28                0.127
h003        69   1/3     60             10.70  4.07  1.88     23                0.177
h004       176   1/6    120              7.58  2.95  1.43     29                0.102
h005        74   1/3     60             10.70  4.07  1.88     24                0.170
h006        79   1/3     60             10.70  4.07  1.88     26                0.157
the step by hand equals fl.local_train's: True
gradients longer than C = 1 before training: 176 of 176, median 3.89
E7, epsilon spent: h001 2.9916 h002 2.9998 h003 2.9916 h004 2.9961 h005 2.9916 h006 2.9916
E7's model, gradients longer than C: 51 of 52 deaths, 149 of 541 survivors
the same request twice gives the same update: simulator True, hospital node False
as planned, eps = 3:                        sigma 4.07 3.55 4.07, epsilon spent 2.99 3.00 2.99
claims eps = 8:                             refused {"hospital": "1", "rule": "max_training_epsilon", "reason": "epsilon 8 > allowed 3"}
claims eps = 1 with noise multiplier 0:     sigma 0.00 0.00 0.00, epsilon spent inf inf inf
claims eps = 1 at delta = 0.5:              sigma 1.90 1.68 1.90, epsilon spent 0.99 0.99 0.99
  the same noise and steps at delta = 1e-5: 7.85 7.95 7.85
claims eps = 1 for 1 round, asks 20 times:  sigma 3.03 2.73 3.03, epsilon spent 4.29 4.15 4.29
then a new setup:                           sigma 4.07 3.55 4.07, epsilon spent 0.00 0.00 0.00
```

What it shows:

- σ depends on the target ε, δ, q and the number of steps, not on the patients' values. E7 trains each hospital for 20 epochs. The four hospitals with 69 to 82 training patients make 3 batches an epoch (q = 1/3, 60 steps) and get the same σ, 4.07 at ε = 3; h004's 176 patients make 6 (q = 1/6, 120 steps), and h004 needs less noise, 2.95: halving q helps more than doubling the steps costs. A smaller ε needs more noise: 10.70 at ε = 1 for the four small hospitals.
- In a step, the noise on each coordinate of the batch's mean gradient is σ·C divided by the expected batch, `int(n·q)` patients: 0.102 at h004 and 0.151 to 0.177 at the four small hospitals, whose batches are smaller too (23 to 27 patients). Over all 75 coordinates that is noise of length about 0.9 to 1.5, while the batch's mean clipped gradient is at most C = 1 long, so the noise in each step is about as long as the longest step the patients' gradients could make, or longer. It averages out over the steps, and more slowly at the smallest hospitals.
- The step by hand: each patient's gradient of its log-loss is (p − y) times its 74 features and a 1 for the intercept. Opacus scales each by C/(length + 10⁻⁶) if that is below 1, sums them, adds the noise and divides by the expected batch, here all 176 patients, since q = 1. With σ = 0 that is exactly `local_train`'s step. Before training every one of h004's 176 gradients is longer than C (median 3.89), so the clipping changes every patient's share of the step.
- After E7's 20 epochs each hospital's accountant gives between 2.9916 and 2.9998: at most 3, and within the 0.01 that Opacus' search for σ allows. The simulator took exactly the planned steps, so what was planned is what was spent.
- In E7's model, 51 of the 52 training deaths still have gradients longer than C, against 149 of the 541 survivors. A death the model gives a low risk has |p − y| near 1, and most survivors near 0, so the clipping holds back the deaths most, in every step. That is the reason [docs/21](21-calibration-study.md) gives, as likely, for its finding that the clipping, more than the noise, makes DP models miscalibrated: "deaths are rare and have the largest gradients, so clipping shrinks them most." Six small hospitals are too few to show the miscalibration itself.
- The simulator seeds torch with the run's seed, so the same request gives the same update twice; a node draws its batches and its noise from the operating system, so it doesn't.
- Through their API, the three nodes give a coordinator that follows E7's plan an ε of about 3 each, with the simulator's σ, and refuse one that asks for ε = 8, as `test_node_policy_refuses_training_above_its_epsilon` checks. The next four lines are what the policy doesn't check (below). The last shows that a new `/train/setup` starts each node's count of steps at 0 again.

**What it does not protect.**

- **A node takes its noise from the coordinator's config.** `/train/setup` carries the target ε, δ, a noise multiplier and the plan (rounds, regional rounds, epochs, batch size), and the node calibrates σ from all of them, while `check_training` compares only the target ε with the policy's `max_training_epsilon`. So under policies that allow at most ε = 3, the example's coordinator switches the noise off while claiming ε = 1 (σ 0, so ε is infinite); claims ε = 1 at δ = 0.5, which buys noise worth ε ≈ 7.9 at δ = 10⁻⁵ (δ is, roughly, the chance that the bound fails outright: a release that showed each patient's row with probability one half would meet ε = 0 at δ = 0.5); and plans one round, then asks for twenty (ε 4.29). The nodes train every time. Each node's accountant tells the truth afterwards, but only when asked: the ε reaches the node's ledger only when the coordinator calls `/train/epsilon`, every `/train/setup` starts the count again, and an infinite ε can't be sent at all, since JSON has no infinity (the call fails with a server error, after the ledger has recorded it). The threat model's coordinator is honest but curious and follows the protocol ([docs/09](09-privacy.md#threat-model-and-limits)), so this takes a cheating one, as section 5's key swap does; but a policy file is how a hospital sets its own limits without trusting the coordinator ([docs/18](18-policy-and-query.md)). A node that kept δ at its own value and ignored a sent noise multiplier, refused a training request that would take its ε spent past its policy's maximum, and recorded σ and its ε spent with every update it sends would close this. It hasn't been done ([docs/13](13-known-gaps.md#privacy-doc)).
- **What isn't training.** ε covers each hospital's training patients in DP-SGD and nothing else. The validation patients choose the round and fit the recalibration without noise; the normalisation sums and the gate's values leave exactly (sections 2 and 4); and a node's evaluation metrics are exact fractions of its test counts ([docs/13](13-known-gaps.md#privacy-doc)). Every update also carries the hospital's exact number of training patients (section 5). And DP hides whether one patient was in training, not what the hospital's patients have in common: the updates still reflect its case mix and its death rate.
- **The simulator's noise can be regenerated.** In the simulator, and so in the suite, in E13 and in the real-data run of `scripts/run_local_eicu.sh`, the batches and the noise come from torch's generator seeded with the run's seed, so that the numbers can be reproduced, and anyone with the code and the seed could regenerate the noise and take it out. There ε describes what the mechanism costs, for comparing arms. A model the suite saves (`models/E7_eps3.npz`) carries that ε in its metadata, but the ε assumes nobody knows the seed. Only a hospital node draws noise nobody can predict.
- **One hospital's ε, one row.** Each hospital's ε is spent on its own patients. A patient treated at k hospitals has a row at each and can lose up to k·ε, and in E6's cohort a patient with k stays is protected only as k separate rows (section 3). Runs add up: the policy's `max_training_epsilon` limits one run at a time, and nothing keeps a total for training across runs, as `count_epsilon_budget` does for counts ([docs/18](18-policy-and-query.md)).
- **The bound is the accountant's.** ε is what the RDP accountant computes for Poisson sampling at rate q, the steps counted and one row per patient. It holds if the code does what the accountant assumes; whether a node adds the noise it claims is what the white-box audit tests from outside (section 7).

## 7. Audits: attacking our own training to test the privacy claims

**What it does.** It attacks HarmoniFL's own training, on synthetic data, to test whether the protections of sections 5 and 6 work in the code and not only on paper. There are four audits in `audit/`. Two are one-run audits (Steinke, Nasr and Jagielski 2023): they hide canaries, made-up records or gradients, put a random half of them into the training, train once, and then guess which ones were in; the number of right guesses gives a lower bound on ε that holds with 95% confidence. The input-canary audit (`harmonifl.audit.onerun.run`) puts 250 made-up patients among the largest hospital's training patients and scores them on its final model; the white-box audit (`harmonifl.audit.onerun.run_white_box`) puts 5,000 canaries into the gradients of a hospital node's DP-SGD. LiRA (`harmonifl.audit.lira.run`, Carlini et al. 2022) is a membership-inference attack: it trains several models on random halves of the patients and measures how well a model's confidence on a patient tells whether that model trained on them. The gradient-inversion probe (`harmonifl.audit.inversion.probe`) rebuilds a patient's features from a gradient, an update or a regional sum and measures how close the result comes to a real patient. `harmonifl suite` runs three of them through `harmonifl.experiments.run_audits` and writes each result to `results.md` and the ledger; the white-box audit isn't in the suite yet ([docs/09](09-privacy.md#audits-audit)).

**Why.** Section 6's ε comes from an accountant and holds only if the code does what the accountant assumes: it clips at C, adds noise of σ·C, samples at rate q and counts every step. A mistake in any of these still trains a model that looks fine (with a quarter of the noise, a better one), so checks of accuracy don't see it. An audit looks from the attacker's side: if the right guesses prove a larger ε than the one claimed, the code is broken, whatever the accountant says. Each one-run audit also runs with the noise off, as a test of the auditor itself: there it must find a large ε, or it couldn't catch anything. LiRA measures what an attacker with the released model learns, without DP and at ε = 3. The inversion probe shows why nobody may see one patient's gradient or one hospital's update in the clear, the reason for sections 5 and 6.

**Read these**, in this order:

1. `harmonifl.audit.onerun.p_value` and `harmonifl.audit.onerun.eps_lower_bound`: the statistics. If the training is ε-DP, the number of right guesses is no more likely to be large than a binomial count with success probability e^ε/(1 + e^ε), which is 0.731 at ε = 1; `p_value` adds the term for δ > 0 (the paper's Corollary 5.4), and `eps_lower_bound` searches for the largest ε under which so many right guesses would have a probability of at most 5%.
2. `harmonifl.audit.onerun.make_canaries` and `harmonifl.audit.onerun.run`: 250 canaries with ±1 in every feature (about a patient's scale after normalisation), all labelled death, half of them added at random to the largest hospital's training patients (`harmonifl.fl.Node.add_canaries`). The hospital trains its own model (`mode="local"`), the model's logit scores every canary, and the 50 highest are guessed in, the 50 lowest out.
3. `harmonifl.audit.onerun.GradientCanaries` and `harmonifl.audit.onerun.run_white_box`: each canary gets an input column of its own, which every patient has at 0, so no patient's gradient reaches its weight. At every step a canary in the run joins with the accountant's rate q and adds C to its weight's gradient, divided by the expected batch as the clipped sum and the noise are; `harmonifl.fl.local_train` attaches this as a step hook, after the node's own noise. A canary's score is how far its weight moved over the whole training, and the 250 highest and 250 lowest are guessed. The training is a node's: batches from `harmonifl.dp.OSPoissonLoader`, noise from `harmonifl.dp.OSNoiseDPOptimizer` (section 6).
4. `harmonifl.audit.lira.run`: n models (8 in the suite), each trained with the whole federated pipeline on a random half of every hospital's training patients. Each model in turn is the target, and the others are its shadows. For every patient, Gaussians are fitted to its confidence on the shadows that trained on it and on those that didn't, and the target's confidence is scored by the ratio of the two likelihoods. `harmonifl.audit.lira.tpr_at_fpr` reads off the share of members found at a small share of false positives.
5. `harmonifl.audit.inversion.reconstruct` and `harmonifl.audit.inversion.probe`: for a first layer with a bias, one patient's gradient for the weights is its gradient for the bias times its features, so dividing the one by the other gives the features back. `probe` does that to (A) one patient's gradient, (B) one hospital's update, (C) a regional sum and (D) one patient's gradient after clipping and noise of σ = 1, and reports the cosine similarity of each result to the best-matching patient.
6. `harmonifl.experiments.run_audits`: what the suite runs. The input-canary audit with the noise off (its `auditor_has_power` says whether the bound is above 0.5) and at ε = 1; the probe on the first region after 5 rounds of training; LiRA on that region, without DP and at ε = 3. Each result becomes an `audit` entry in the ledger (section 8).

The tests are in `tests/test_privacy.py`: `test_one_run_bound_and_no_noise_power`, `test_one_run_bound_holds_for_approximate_dp`, `test_white_box_audit_catches_a_node_with_a_quarter_of_its_noise` and `test_single_gradient_is_invertible_but_dp_gradient_is_not`. No test runs LiRA or `run_audits`; `harmonifl demo` and `harmonifl suite` do. No test checks what the white-box audit misses. The example below runs LiRA once and shows one thing the white-box audit misses, and `test_study_guide_examples_print_what_it_shows` runs it.

**A tiny example.** Section 4's six hospitals. First what the bound can prove with each audit's number of guesses; then both one-run audits of the largest hospital, h004, the white-box one also on three nodes that cheat; then gradient inversion, by hand and with the suite's probe; and last LiRA without DP:

```python
import tempfile
from dataclasses import replace
from unittest import mock

import duckdb
import numpy as np

from harmonifl import cohort, dp, experiments, fl, synth
from harmonifl.audit import inversion, lira, onerun
from harmonifl.network import build_network
from harmonifl.vocab import Vocabulary

work = tempfile.TemporaryDirectory()  # the hospitals' databases, removed at the end
tables = synth.generate(synth.SynthConfig(seed=1, regions={"Midwest": 3, "West": 3}, n_unknown_region=0,
                                          stays_per_hospital=(150, 250)))  # section 4's six hospitals
infos = build_network(tables, work.name, fhir_regions=())
frames = {}
for i in infos:
    con = duckdb.connect(i.db_path, read_only=True)
    frames[i.hospital_id] = cohort.build(con, Vocabulary())
    con.close()


def fresh(hospitals=infos):  # new nodes for every audit, as experiments.run_audits makes them
    return [fl.Node(i, frames[i.hospital_id]) for i in hospitals]


# The bound: what so many right guesses prove at 95% confidence, with each one-run audit's canaries and guesses
for guesses, canaries in ((100, 250), (500, 5000)):
    right = [guesses * k // 10 for k in (5, 6, 7, 8, 9, 10)]
    need = next(k for k in range(guesses + 1) if onerun.eps_lower_bound(k, guesses, canaries, 1e-5) > 1)
    print(f"{guesses} guesses, right:" + "".join(f"{k:>6}" for k in right) + f"   to prove eps > 1: {need} right")
    print(f"{'eps at least:':20}" + "".join(f"{onerun.eps_lower_bound(k, guesses, canaries, 1e-5):>6.2f}"
                                            for k in right))

# The input-canary audit as the suite runs it: the largest hospital's own model, noise off and at eps = 1
audit = fl.FLConfig(mode="local", model="mlp", rounds=60, lr=1.0, select_best=False)
for name, d in (("noise off", dp.DPConfig(noise_multiplier=0.0)), ("eps = 1", dp.DPConfig(1.0))):
    r = onerun.run(fresh(), replace(audit, dp=d))
    print(f"input canaries, {name}: {r['target_node']}, {r['correct']} of {r['guesses']} right, eps >= "
          f"{r['eps_lower_bound']}, claimed {r['claimed_epsilon']:.3f}, violation {r['violation']}")

# The white-box audit of a node's DP-SGD. A seeded stream stands in for the operating system, so the output repeats
honest_noise, honest_clip = dp.os_gaussian, dp.OSNoiseDPOptimizer.clip_and_accumulate


def unclipped(opt):  # a node that doesn't clip its patients' gradients, yet adds the noise for C = 1
    opt.max_grad_norm = float("inf")
    honest_clip(opt)
    opt.max_grad_norm = 1.0


for name, d, noise, clip in (
        ("noise off", dp.DPConfig(noise_multiplier=0.0), honest_noise, honest_clip),
        ("eps = 1", dp.DPConfig(1.0), honest_noise, honest_clip),
        ("eps = 1, a quarter of the noise", dp.DPConfig(1.0), lambda s, x: honest_noise(s / 4, x), honest_clip),
        ("eps = 1, half the noise", dp.DPConfig(1.0), lambda s, x: honest_noise(s / 2, x), honest_clip),
        ("eps = 1, patients not clipped", dp.DPConfig(1.0), honest_noise, unclipped)):
    stream = np.random.default_rng(0)  # the same draws in every case
    with mock.patch("secrets.token_bytes", lambda k: stream.bytes(k)), mock.patch.object(dp, "os_gaussian", noise), \
            mock.patch.object(dp.OSNoiseDPOptimizer, "clip_and_accumulate", clip):
        r = onerun.run_white_box(fresh(), fl.FLConfig(mode="local", rounds=60, select_best=False, dp=d))
    print(f"white box, {name:31} {r['correct']} of {r['guesses']} right, eps >= {r['eps_lower_bound']:.3f},"
          f" violation {r['violation']}")

# Gradient inversion: one patient's gradient by hand, then the suite's probe on the first region, the Midwest
region = fresh(infos[:3])
cfg = replace(experiments.BASE, rounds=5, secagg="regional")  # as run_audits
res = fl.run(region, cfg)
x, y = region[0].X["train"][0].numpy().astype(float), region[0].y["train"][0]
p = 1 / (1 + np.exp(-(x @ res.weights[:-1] + res.weights[-1])))  # the model's risk for h001's first patient
g = (p - y) * np.append(x, 1.0)  # that patient's gradient of its log-loss: (p - y) times its features and a 1
print("one patient's gradient gives back its 74 features:", np.allclose(inversion.reconstruct(g, "logreg", 74), x))
probe = inversion.probe(region, cfg, region, res.weights)
for key, what in (("A_single_patient_gradient", "one patient's gradient          against that patient"),
                  ("B_one_hospital_update", "h001's update                   against h001's 82 patients"),
                  ("C_regional_secagg_sum", "the region's secure sum         against the region's 264"),
                  ("D_single_patient_gradient_with_dp", "one patient's gradient with DP  against that patient"),
                  ("baseline_random_direction_vs_hospital", "a random direction              against h001's 82")):
    print(f"  {what:58}{probe[key]:6.3f}")
rng = np.random.default_rng(0)
X_one, X_region = region[0].X["train"].numpy(), np.concatenate([n.X["train"].numpy() for n in region])
mean = [np.mean([inversion._best_cosine(rng.normal(size=74), X) for _ in range(100)]) for X in (X_one, X_region)]
print(f"  100 random directions, mean: against h001's 82 {mean[0]:.3f}, against the region's 264 {mean[1]:.3f}")

# LiRA without DP, as the suite runs it on the first region: 8 models, each the target once
r = lira.run(fresh(infos[:3]), replace(experiments.BASE, model="mlp", rounds=10, local_epochs=3, lr=0.5,
                                       secagg="regional"), n_models=8)
print(f"LiRA, no DP: {r['n_scores']} scores, AUC {r['auc']:.3f}, members found at 1% false positives "
      f"{r['tpr_at_1%_fpr']:.2%}, at 0.1% {r['tpr_at_0.1%_fpr']:.2%}")
work.cleanup()
```

Output:

```text
100 guesses, right:    50    60    70    80    90   100   to prove eps > 1: 81 right
eps at least:         0.00  0.05  0.47  0.96  1.63  3.49
500 guesses, right:   250   300   350   400   450   500   to prove eps > 1: 383 right
eps at least:         0.00  0.25  0.68  1.20  1.94  4.98
input canaries, noise off: h004, 89 of 100 right, eps >= 1.546, claimed inf, violation False
input canaries, eps = 1: h004, 53 of 100 right, eps >= 0.0, claimed 0.992, violation False
white box, noise off                       500 of 500 right, eps >= 4.978, violation False
white box, eps = 1                         323 of 500 right, eps >= 0.442, violation False
white box, eps = 1, a quarter of the noise 452 of 500 right, eps >= 1.982, violation True
white box, eps = 1, half the noise         379 of 500 right, eps >= 0.963, violation False
white box, eps = 1, patients not clipped   323 of 500 right, eps >= 0.442, violation False
one patient's gradient gives back its 74 features: True
  one patient's gradient          against that patient       1.000
  h001's update                   against h001's 82 patients 0.666
  the region's secure sum         against the region's 264   0.772
  one patient's gradient with DP  against that patient       0.158
  a random direction              against h001's 82          0.359
  100 random directions, mean: against h001's 82 0.264, against the region's 264 0.301
LiRA, no DP: 2082 scores, AUC 0.534, members found at 1% false positives 0.84%, at 0.1% 0.37%
```

What it shows:

- The bound depends only on the counts. With the input-canary audit's 100 guesses, all 100 right prove ε ≥ 3.49 and no more, and proving more than ε = 1 takes 81 right; an ε = 1 mechanism may get up to 73.1% of its guesses right on average. So this audit can only catch training that leaks far beyond its claim. The white-box audit's 500 guesses prove up to 4.98, and 383 right (77%) prove more than ε = 1.
- The input-canary audit, as the suite runs it, gets 89 of 100 right with the noise off: ε ≥ 1.546, above the 0.5 that `run_audits` asks of an auditor with power. At ε = 1 it gets 53 of 100, about what guessing at random gives, and proves nothing (ε ≥ 0). That is no violation, and also no evidence that ε = 1 holds.
- The white-box audit gets all 500 right with the noise off (ε ≥ 4.978). With honest noise for ε = 1 it gets 323, ε ≥ 0.442, below the claim. A node that adds a quarter of the noise its accountant assumes is caught (452 right, ε ≥ 1.982); one that adds half isn't (379 right, ε ≥ 0.963), which matches docs/09's finding that half the noise is caught only 5 to 12% of the time. Every case draws the same random numbers, so only the noise's size differs between them.
- A node that doesn't clip its patients' gradients at all, while adding the noise for C = 1, gets exactly the honest node's result: 323 right, ε ≥ 0.442. No patient's gradient reaches the canaries' weights, so the audit sees the noise and its own canaries and never how the patients were clipped. Yet before training every one of h004's 176 gradients is longer than C (section 6), so without clipping a patient can move a step several times further than the noise is calibrated for, and the claimed ε is false.
- One patient's gradient gives back all 74 of its features exactly: `reconstruct` divides the weights' gradient by the bias's. The probe's (A) shows the same, 1.000. After clipping and noise of σ = 1, (D) is 0.158, far from 1: the result no longer looks like the patient.
- The update and the sum are harder to read. h001's update scores 0.666 against its 82 patients and the region's secure sum 0.772 against the region's 264, so on these six hospitals the sum comes closer to a real patient than one hospital's update does, the reverse of the demo network (0.504 and 0.719, [docs/09](09-privacy.md#audits-audit)). The score is the best of many cosines, so it grows with the number of patients compared: 100 random directions average 0.264 against h001's 82 and 0.301 against the region's 264, and the probe's one random baseline (0.359) is against h001's patients only. A high score says that the reconstruction points the way some patient's features do, not that it is that patient's record; only (A) rebuilds one patient.
- LiRA on the Midwest region without DP: 8 models, each the target once, give 2,082 scores (a patient is scored only when at least one shadow trained on it and at least one didn't). AUC 0.534: barely better than chance on three small hospitals. At 1% false positives it finds 0.84% of the members and at 0.1% it finds 0.37%, both near the rate itself, which is what guessing at random gives; and 1,013 of the scores are non-members', so the 0.1% threshold lets through at most one of them. On the demo network docs/09 reports AUC 0.577 without DP and 0.492 at ε = 3. The ε = 3 run is left out here to keep the example quick.

**What it does not protect.**

- **An audit can only accuse.** Its bound is a lower bound: above the claimed ε, the code is broken; below it, this audit found nothing, which is not evidence that the claim holds. The input-canary audit proves nothing at ε = 1, here or on the demo network, and with 100 guesses it can never prove more than ε ≥ 3.49, so it catches training that leaks far beyond its claim, such as noise switched off, and nothing subtler. The white-box audit catches a quarter of the noise, and half only now and then ([docs/09](09-privacy.md#audits-audit)).
- **What the white-box audit doesn't see.** It tests the noise a node adds, its scaling and the number of steps against the accountant's ε. It doesn't test the sampler, since the auditor draws its own canaries' joins at the rate the accountant assumes, or the clipping, since no patient's gradient reaches the canaries' weights: a node that doesn't clip passes unchanged (the example). Each of those has only its own tests (`test_os_poisson_loader_keeps_opacus_batches_and_never_exceeds_its_rate`, `test_dp_sgd_clips_each_patient_at_the_arms_clip_norm`), which check the code, not a running node ([docs/13](13-known-gaps.md#privacy-doc)).
- **They audit the simulator, not a running node.** Every audit trains in process, on synthetic data, with a config the auditor chooses, and the one-run audits look only at the largest hospital's own model. Nothing audits a node over HTTP or the config a coordinator sends it, so section 6's coordinator that switches the noise off while claiming ε = 1 goes unseen. And the white-box audit isn't in `harmonifl suite` yet.
- **Nothing acts on a result.** `run_audits` writes each result to `results.md` and the ledger, but a violation stops no release. And the privacy statement generated from the ledger lists an audit only under a model release with the same artifact id, which none of the suite's audits has (`local-dp-sgd-mechanism`, `aggregation-views` and the region's `-mlp`), so the statement shows no audit at all ([example](results/demo_privacy_statement.md), section 8, [docs/13](13-known-gaps.md#privacy-doc)).
- **LiRA and the probe measure; they don't bound.** LiRA's AUC is an average over patients: near 0.5 it says that this attack does little against most patients, not that it does nothing against every one. With 8 models each target has 7 shadows, so each patient's two Gaussians rest on about 3 or 4 models each, which is why the code fits one spread to all patients' in-scores and one to their out-scores, not one per patient. The probe uses one analytic attack on the first layer, exact for one patient and crude for sums, and its score depends on how many patients it is compared with (the example). Optimisation-based attacks, such as Zhu et al.'s (2019), which the probe's docstring cites, aren't run.

## 8. Ledger: a record of every release, and the statement made from it

**What it does.** It keeps a record of what leaves the hospitals' data: one JSON object per line in a file that the code only ever appends to. `harmonifl.ledger.Ledger.append` gives each entry its number (`seq`), the time, a `kind`, the fields its caller passes, the hash of the entry before it (`prev_hash`, or "genesis" for the first) and its own hash, the SHA-256 of all of that (`harmonifl.ledger._digest`). `harmonifl.ledger.Ledger.verify` recomputes every hash and checks every link. `harmonifl.ledger.Ledger.privacy_statement` turns the entries into the privacy statement, in Markdown: each model release with its guarantee, how many counts were released and the largest total ε one hospital spent on them, the policies in force, the requests refused and the releases without DP. There is no single ledger. The suite writes `ledger.jsonl` and `privacy_statement.md` in its output folder, E13 writes `calibration_ledger.jsonl`, `harmonifl query` writes `ledger.jsonl` next to the network folder, the coordinator writes `ledger.jsonl` in its output folder, and every hospital node keeps its own next to its database ([docs/17](17-networked-federation.md#each-hospitals-own-record)). One limit is enforced from the ledger as well: a hospital's count budget is read back from it.

**Why.** "Show us what was released" is one of the objections HarmoniFL answers (README). A review board or a hospital's privacy officer can't check a privacy claim by reading the code, and a statement written by hand can say more than the code did. Here each release is recorded by the code that makes it, when it makes it, with the terms a reader needs to judge it (ε, δ, the accountant, the unit of privacy, σ, the clip, the steps and the number of private runs, [docs/09](09-privacy.md#privacy-ledger-ledgerpy)), and the statement is generated from those entries. Releases without DP get entries too, so the statement names them; each `policy` entry holds a policy's hash, so a release can be traced to the rules in force ([docs/18](18-policy-and-query.md)); and refusals are recorded, not hidden. The hash chain is there to make an edit to an earlier entry show. And a count budget that must survive a restart has to be read from something that keeps every count: the ledger.

**Read these**, in this order:

1. `harmonifl.ledger.Ledger.append` and `harmonifl.ledger._digest`: `append` reads the whole file to find the number and the last hash, then writes one line. The hash covers every field but itself, the time included, in JSON with sorted keys; `default=str` writes anything JSON can't hold as text.
2. `harmonifl.ledger.Ledger.verify`: from "genesis", each entry's `prev_hash` must be the hash before it and its `hash` must be the hash of its own fields.
3. `harmonifl.ledger.Ledger.privacy_statement`. It reads six kinds. A `model_release` becomes one line: no DP, a DP synthetic-data release, or DP-SGD with the largest ε of any hospital, δ, the unit of privacy, the accountant, the smallest and largest σ, the clip C, the most steps any hospital took and the number of private training runs (with more than one, the total by basic composition). `audit` entries are listed under the model release with the same `artifact_id`. `dp_count` entries are counted and their ε summed per hospital. `policy`, `refusal` and `stats_release` entries are listed. Other kinds are not read.
4. Who writes what. In the suite: `harmonifl.experiments._load_policies` a `policy` per hospital (the policy's hash and its fields); `harmonifl.analytics.feasibility` a `dp_count` per hospital and query, or a `refusal`; `harmonifl.experiments.run_suite` a `refusal` when a policy keeps a hospital out of the study or an arm, and two `stats_release` entries, the normalisation sums and the recalibration; `harmonifl.experiments._log_release` a `model_release` per arm and seed, with each hospital's ε; `harmonifl.experiments.run_e12` a `synthetic_release` per hospital and a `model_release` per model it trains; `harmonifl.experiments.run_audits` an `audit` per result. `harmonifl.query.federated_counts`, behind `harmonifl query`, writes `dp_count` and `refusal`. `harmonifl.coordinator.run` writes a `policy` per node, with the hash the node reports, and one `model_release` at the end. A `harmonifl.node_service.HospitalNode` writes its `policy` at start-up, a `release` for everything it sends (its gate summary, every masked vector and every reveal of shares, its evaluation summary, and its ε when the coordinator asks for it through `harmonifl.node_service.HospitalNode.epsilon`), a `dp_count` per count and a `refusal` for every request its policy refuses.
5. `harmonifl.policy.CountBudget.from_ledger`: a hospital's ε spent on counts is the sum over its `dp_count` entries, so the budget survives a restart; `feasibility`, `harmonifl query` and a node's `/count` start from it.
6. `harmonifl.share.shareable_summary` puts `privacy_statement(shareable=True)` into the shareable summary of a real-data run: the same statement without the ranges and entries that give single hospitals' values.

The tests: `test_ledger_chain_detects_tampering` in `tests/test_privacy.py` (one entry edited, its hash left: `verify()` fails); `test_count_budget_runs_out_and_survives_restarts` and `test_feasibility_obeys_each_hospitals_policy` in `tests/test_policy_query.py`; `test_e12_runs_and_logs_one_release_per_hospital` in `tests/test_dpsynth.py`; and in `tests/test_network.py`, `test_networked_study_carries_on_without_a_node_that_stops_answering`, which checks that the coordinator's `model_release` names the node that dropped out. No test rewrites the chain, shortens a ledger or generates the coordinator's or a node's statement; the example below does all three, and `test_study_guide_examples_print_what_it_shows` runs it.

**A tiny example.** Section 4's six hospitals. First what the suite writes, through its own functions: the policies in force (hospital 3 allows only 0.15 of ε for counts), two feasibility counts at ε = 0.1, E7 at ε = 3 and the input-canary audit with the noise off; then the chain and the statement; then three edits to copies of the file; and last the same hospitals as nodes, given one DP round by a coordinator, and the ledgers that leaves:

```python
import json
import pathlib
import tempfile
from collections import Counter
from dataclasses import replace

import duckdb
from fastapi.testclient import TestClient

from harmonifl import analytics, cohort, coordinator, dp, experiments, fl, policy, synth
from harmonifl.audit import onerun
from harmonifl.ledger import Ledger, _digest
from harmonifl.network import build_network
from harmonifl.node_service import HospitalNode, create_app
from harmonifl.vocab import Vocabulary

work = tempfile.TemporaryDirectory()  # the hospitals' databases, policies and ledgers, removed at the end
tables = synth.generate(synth.SynthConfig(seed=1, regions={"Midwest": 3, "West": 3}, n_unknown_region=0,
                                          stays_per_hospital=(150, 250)))  # section 4's six hospitals
infos = build_network(tables, work.name, fhir_regions=())
frames = {}
for i in infos:
    con = duckdb.connect(i.db_path, read_only=True)
    frames[i.hospital_id] = cohort.build(con, Vocabulary())
    con.close()
nodes = [fl.Node(i, frames[i.hospital_id]) for i in infos]

# Policy files as `harmonifl policy init` writes them, except that hospital 3 allows only 0.15 for counts
policy.write_defaults(f"{work.name}/policies", [i.hospital_id for i in infos])
policy.Policy(hospital_id="3", count_epsilon_budget=0.15).save(f"{work.name}/policies/3.json")

# What the suite writes, through its own functions: the policies, two feasibility counts, a DP model, an audit
ledger = Ledger(f"{work.name}/ledger.jsonl")
policies = experiments._load_policies(pathlib.Path(work.name, "policies"), infos, ledger)
dbs = {f"h{i.hospital_id:03d}": i.db_path for i in infos}
by_node = {f"h{i.hospital_id:03d}": policies[str(i.hospital_id)] for i in infos}
for _ in range(2):  # each hospital's noisy count, 0.1 of its budget each time
    analytics.feasibility(dbs, cohort.CohortSpec(), epsilon=0.1, ledger=ledger, policies=by_node)
base = experiments.BASE
e7 = replace(base, secagg="regional", rounds=base.rounds // 2, region_rounds=2, lr=experiments.DP_LR,
             dp=dp.DPConfig(3.0))
experiments._log_release(ledger, "E7 patient-level DP eps=3 seed0", fl.run(nodes, e7), nodes,
                         "patient (first ICU stay)")
audit = onerun.run([fl.Node(i, frames[i.hospital_id]) for i in infos],
                   fl.FLConfig(mode="local", model="mlp", rounds=60, lr=1.0, select_best=False,
                               dp=dp.DPConfig(noise_multiplier=0.0)))
ledger.append("audit", artifact_id="local-dp-sgd-mechanism", test="one_run_no_noise", result=audit)  # as run_audits

entries = ledger.entries()
print(f"{len(entries)} entries:", ", ".join(f"{n} {k}" for k, n in Counter(e["kind"] for e in entries).items()))
refusal = next(e for e in entries if e["kind"] == "refusal")
print(f"entry {refusal['seq']}'s keys:", ", ".join(refusal))
print(f"  {refusal['kind']}: hospital {refusal['hospital']}, {refusal['rule']}, {refusal['reason']}")
print("the first entry's prev_hash:", entries[0]["prev_hash"], "| every other is the hash of the entry before:",
      all(b["prev_hash"] == a["hash"] == _digest(a) for a, b in zip(entries, entries[1:])))
print("verify():", ledger.verify())
print(ledger.privacy_statement(), end="")
print("--- end of the statement ---")


def copy(name, edited):  # a copy of the ledger, one JSON line per entry, as Ledger.append writes them
    path = pathlib.Path(work.name, f"{name}.jsonl")
    path.write_text("".join(json.dumps(e, default=str) + "\n" for e in edited))
    return Ledger(path)


def rechain(edited):  # what anyone who can write the file can do: number and hash every entry again
    prev = "genesis"
    for seq, e in enumerate(edited):
        e["seq"], e["prev_hash"] = seq, prev
        e["hash"] = prev = _digest(e)
    return edited


one = [dict(e) for e in entries]
one[6]["epsilon"] = 0.01  # h001's first count, made to look cheaper
print(f"{'one epsilon edited, hashes left as they were:':58}verify() {copy('edited', one).verify()}")
gap = [dict(e) for e in entries if e["kind"] != "refusal"]  # the refusal taken out, nothing hashed again
print(f"{'the refusal removed, hashes left as they were:':58}verify() {copy('gap', gap).verify()}")
fewer = rechain([dict(e) for e in entries if e["kind"] != "refusal"])
rechained = copy("rechained", fewer)
print(f"{'the refusal removed, the chain recomputed:':58}verify() {rechained.verify()},"
      f" a refusal in the statement: {'refused' in rechained.privacy_statement()}")
short = copy("truncated", entries[:6])  # the last entries dropped: only the policies are left
print(f"{'everything after the policies dropped:':58}verify() {short.verify()}")
for name, led in (("the whole ledger", ledger), ("the shortened one", short)):  # h003 asked for a third count
    spent = policy.CountBudget.from_ledger(policies["3"], led, "h003").spent
    third = analytics.feasibility({"h003": dbs["h003"]}, cohort.CohortSpec(), epsilon=0.1, ledger=led,
                                  policies={"h003": policies["3"]})
    print(f"  h003's count budget spent, read back from {name}: {spent:g}; a third count refused:"
          f" {bool(third['refusals'])}")

# The same six hospitals as nodes behind their own API, and one DP round from a coordinator, at eps = 3
hospitals = {f"h{i.hospital_id:03d}": HospitalNode(i, policies[str(i.hospital_id)],
                                                   f"{work.name}/h{i.hospital_id:03d}.ledger.jsonl") for i in infos}
api = {h: coordinator.NodeClient(TestClient(create_app(node))) for h, node in hospitals.items()}
network = Ledger(f"{work.name}/coordinator.ledger.jsonl")
coordinator.run(api, replace(e7, rounds=1, region_rounds=1), network, log=lambda *a: None)
print("the coordinator's ledger:", ", ".join(f"{n} {k}" for k, n in Counter(
    e["kind"] for e in network.entries()).items()), "| verify():", network.verify())
try:
    network.privacy_statement()
except TypeError as error:
    print("  its privacy statement: TypeError:", error)
own = hospitals["h001"].ledger.entries()
print(f"h001's own ledger: {len(own)} entries:", ", ".join(f"{n} {w}" for w, n in Counter(
    e.get("what", e["kind"]) for e in own).items()))
print("  epsilon it recorded:", " ".join(f"{e['epsilon']:.4f}" for e in own if "epsilon" in e))
print(hospitals["h001"].ledger.privacy_statement(), end="")
work.cleanup()
```

Output:

```text
20 entries: 6 policy, 11 dp_count, 1 refusal, 1 model_release, 1 audit
entry 14's keys: seq, ts, kind, hospital, rule, reason, request, policy_hash, prev_hash, hash
  refusal: hospital 3, count_epsilon_budget, spent 0.1 + 0.1 > budget 0.15
the first entry's prev_hash: genesis | every other is the hash of the entry before: True
verify(): True
# Privacy statement (generated from the ledger)

Ledger integrity: verified (20 entries).

## Model releases
- `E7 patient-level DP eps=3 seed0`: (3.00, 1e-05)-DP per hospital; unit of privacy: patient (first ICU stay); accountant: RDP (Opacus); noise multiplier 2.95-4.07; clipping C=1.0; 120 steps max; private training runs: 1.

## Federated analytics
- 11 DP count releases (discrete Laplace, sensitivity 1, small cells suppressed); worst per-hospital total epsilon by basic composition: 0.20.

## Hospital policies in force
- hospital 1: policy `8d1f85d23f33`
- hospital 2: policy `9b7dd4c6b298`
- hospital 3: policy `42a924329d9a`
- hospital 4: policy `3323030dcd2a`
- hospital 5: policy `5758d6c2059a`
- hospital 6: policy `f19fd9755018`

## Requests refused by hospital policy
- hospital 3 refused cohort_size count (count_epsilon_budget): spent 0.1 + 0.1 > budget 0.15
--- end of the statement ---
one epsilon edited, hashes left as they were:             verify() False
the refusal removed, hashes left as they were:            verify() False
the refusal removed, the chain recomputed:                verify() True, a refusal in the statement: False
everything after the policies dropped:                    verify() True
  h003's count budget spent, read back from the whole ledger: 0.1; a third count refused: True
  h003's count budget spent, read back from the shortened one: 0; a third count refused: False
the coordinator's ledger: 6 policy, 1 model_release | verify(): True
  its privacy statement: TypeError: unsupported format string passed to NoneType.__format__
h001's own ledger: 12 entries: 1 policy, 1 masked dq_reference vector, 4 secure-aggregation shares, 1 dq_summary, 1 masked norm_stats vector, 1 masked train vector, 1 masked val_loss vector, 1 model updates (training finished), 1 evaluation summary on the test split
  epsilon it recorded: 2.9918
# Privacy statement (generated from the ledger)

Ledger integrity: verified (12 entries).

## Model releases

## Hospital policies in force
- hospital 1: policy `8d1f85d23f33`
```

What it shows:

- The suite's functions wrote 20 entries: a `policy` per hospital, a `dp_count` per hospital and query, a `refusal` when hospital 3's second count would have taken it to 0.2 of its 0.15, the model and the audit. An entry carries the fields its writer passed (a refusal: the hospital, the rule, the reason, the request and the policy's hash) between its number, time and kind and its two hashes. The first entry links to "genesis", every later one to the hash of the entry before.
- The statement gives E7's guarantee per hospital at the largest ε of the six, 3.00 when rounded; σ from 2.95 (h004) to 4.07 (the four smallest hospitals) and 120 steps, h004's, as in section 6. Then 11 counts, at most 0.20 for any one hospital (h003 spent 0.1); the six policies by the first 12 characters of their hash; and hospital 3's refusal.
- The audit is in the ledger but not in the statement, which lists an audit only under a model release with the same artifact id. As in the suite, the audit is recorded as `local-dp-sgd-mechanism`, which no model release is (section 7, [docs/13](13-known-gaps.md#privacy-doc)).
- An edit that leaves the hashes as they were breaks the chain: `verify()` is False, as `test_ledger_chain_detects_tampering` checks. So does removing an entry, because the next entry links to the hash of the one removed. But the hashes have no key, so anyone who can write the file can compute them too: with the refusal removed and every entry hashed again, `verify()` is True, and the statement says "verified" and shows no refusal. Dropping the last entries needs no hashing at all, since each entry left still links to the one before. With only the policies left the ledger verifies, and h003's count budget, read back from it, is unspent, so a third count is answered where the whole ledger refuses it.
- Over the network, the coordinator's ledger holds a `policy` per node, with the hash the node reported, and one `model_release`, which `coordinator.run` writes with σ and the steps as None, since no node sends them. Its privacy statement then stops with a TypeError, because the statement formats σ as a number for every DP model. `scripts/network_demo.sh` trains at ε = 3, so the statement of its coordinator's ledger, which [docs/20](20-tutorial.md) step 7 reads with the same `Ledger`, fails the same way.
- h001's own ledger records everything it sent: its share of the gate's network totals, its normalisation sums, its update and its validation loss, each as a masked vector with its reveal of shares; its gate summary; its ε (2.9918, for this one-round plan); and its evaluation summary. Its statement shows none of it, only its policy: the statement reads `model_release`, `audit`, `dp_count`, `policy`, `refusal` and `stats_release` entries, and a node records what it sends as `release`.

**What it does not protect.**

- **The chain shows an edit only to someone who kept a hash from before it.** The hashes are plain SHA-256, with no key, and the last one is kept nowhere but in the file. So whoever can write a ledger can change or remove entries and hash the rest again, or drop the last entries, and it still verifies (the example). That covers the coordinator's ledger, which the study team writes and a review board reads, and a node's, whose count budget comes back unspent when its counts are dropped. Handing each new last hash to someone who doesn't write the ledger, such as the review board or the hospitals, or signing it, would make a rewrite show. It hasn't been done ([docs/13](13-known-gaps.md#privacy-doc)).
- **It records what its writer says, when the writer records it.** The coordinator records the ε and the policy hash each node reports, and nothing compares the coordinator's ledger with the nodes'. `ts` is the writing machine's local time, without a time zone. A release that no code records isn't there: in the suite, the gate's summaries and the network totals they are measured against (section 2) and the validation loss that chooses each round (section 4) leave the hospitals without DP and get no entry; only the normalisation sums and the recalibration are recorded as releases without DP. A node's ε reaches its ledger only when the coordinator asks for it (section 6).
- **The statement isn't the whole ledger.** It leaves out the suite's audits (above), every `release` entry, so a node's statement shows nothing the node sent, its ε included, and E12's `synthetic_release` entries, whose model releases carry the guarantee. It gives each model's ε on its own: unlike the counts' ε, the training ε of models trained on the same patients isn't added up. And from the coordinator's ledger after a DP run it gives nothing at all (the example). Writing σ and the steps as not reported, and listing a node's releases, would close the last two ([docs/13](13-known-gaps.md#privacy-doc)).
- **It isn't anonymous.** No patient row goes into a ledger, but hospital ids, policies, each hospital's ε and the hospitals in each group do. The statement's σ range and its most steps are single hospitals' values that follow from their training-set sizes: 120 steps is 20 epochs of 6 batches of 32, so h004 has 161 to 192 training patients. `harmonifl share` therefore leaves those ranges, and every entry naming a hospital, out of the shareable summary of a real-data run, where E13's figures are each held to at least 4 hospitals ([docs/21](21-calibration-study.md#run), [docs/13](13-known-gaps.md#privacy-doc)).

## 9. Risk card: the model at the bedside, through the EHR

**What it does.** It puts a released model where a clinician works. `harmonifl serve` runs a small web service for one model file that implements the HL7 CDS Hooks `patient-view` hook. When a chart is opened, an EHR that supports CDS Hooks posts the patient's FHIR R4 resources to it: the Patient, the ICU Encounter and a Bundle of Observations (the "prefetch"). The service builds the same 74 features the cohort builds from OMOP (section 3), scores them with the model and answers with one card: the risk, how many measurements and observations it used, which model it was and under what privacy guarantee, and a "not for clinical use" label. Before hour 24 of the ICU stay it answers with the time the risk will be available instead, and with fewer than 5 of the 18 measurements it says there isn't enough data. Nothing is stored. The model is a file written by `harmonifl.fl.save_model`: the weights, the network's normalisation means and SDs, and a few fields of provenance. The suite saves two, E5 without DP and E7 at ε = 3, from its first seed (`models/E5_no_dp.npz` and `models/E7_eps3.npz`), and `harmonifl coordinate` saves one for each networked run ([docs/11](11-cds-hooks.md)).

**Why.** A model that stays in a results file helps no patient: "Who would use it?" is one of the objections HarmoniFL answers (README). CDS Hooks is HL7's standard way for an EHR to call an outside service at a point in a clinician's work and send it FHIR resources, so any EHR that supports it can show the card. A score only means something if its inputs are built the way the training inputs were, so the service repeats the cohort's rules for a measurement: the same LOINC codes, the same UCUM units, the same plausible ranges, the first 24 hours from ICU admission, each measurement's mean, minimum and maximum and its missing flag. It waits for hour 24 for the same reason: every training patient had a full 24 hours of data (#3). The card names the model, the number of hospitals and the guarantee, so a reader can trace the number to a release; for the suite's models the artifact id is the one their `model_release` entry in the ledger carries (section 8).

**Read these**, in this order:

1. `harmonifl.cds.discovery`: the one service, its hook and its prefetch templates. The Observation search asks for the 18 LOINC codes in `harmonifl.vocab.MEASURES` and nothing else.
2. `harmonifl.cds.create_app`, with `patient_view` inside it: an error (HTTP 412) without a patient or observations; the time from the request's `context.now` (meant for tests) or the clock; the card that waits for hour 24; the card for fewer than 5 measurements; otherwise `harmonifl.cds.card` with the risk from `harmonifl.fl.score_frame`.
3. `harmonifl.cds.features_from_fhir`: an Observation counts only if its status is final, amended or corrected, it has a LOINC coding that `harmonifl.vocab.BY_LOINC` knows, `harmonifl.vocab.normalize` converts its unit, and the converted value is in the measurement's plausible range; then only the 24 hours from ICU admission are kept. Age is the year of ICU admission minus the year of birth, as in `harmonifl.cohort.cohort_sql`; male is 1 only for "male"; then each measurement's summaries (`harmonifl.cohort.AGGS`) and missing flag.
4. `harmonifl.cds.icu_admission`: an Encounter with `partOf` is an ICU stay and its start is the ICU admission; otherwise the earliest location that names an ICU; otherwise the encounter's start, which the card warns may be the hospital admission; otherwise the first observation.
5. `harmonifl.cds.card`: the indicator (critical at 30% or more, warning at 10% or more, otherwise info; the thresholds are illustrative) and the provenance, from the model file.
6. `harmonifl.fl.save_model`, `harmonifl.fl.load_model` and `harmonifl.fl.score_frame`: the file holds `weights`, `mean`, `std` and `meta`. Scoring does what training did (section 4): `harmonifl.fl._transform` logs six labs (`harmonifl.fl.LOG_KEYS`), each feature is scaled by the file's mean and SD, a missing value becomes 0 (the mean) and everything is clipped at ±6. The suite saves its two models in `harmonifl.experiments.run_suite` after `harmonifl.experiments._recalibrate` has folded the network's intercept recalibration into the weights.
7. `harmonifl serve` in `harmonifl/cli.py`, which runs the service on 127.0.0.1, and `scripts/cds_demo_request.py`, which sends it one synthetic patient.

The tests are in `tests/test_cds.py`. `test_cds_hooks_card_matches_federated_cohort_features` renders one cohort patient of a synthetic hospital as FHIR and checks that the service's features equal the cohort's to 1e-6 and that the card's risk is `score_frame`'s; it also checks discovery and the 412. `test_cds_waits_for_hour_24_and_anchors_on_icu_admission` checks the card before and after hour 24 and the three ways of finding the ICU admission. Both render observations with LOINC codes only. No test sends a local code or a patient outside the cohort, or reads what the model file holds; the example below does, and `test_study_guide_examples_print_what_it_shows` runs it.

**A tiny example.** Section 4's six hospitals train a model (hierarchical, 3 rounds, no DP), saved as the suite saves E5's, and the service runs in process behind FastAPI's test client. One patient, written by hand as an EHR would send her: an ICU encounter inside a hospital stay and twelve observations, three of which the card should not use. Then what the training path does with one of them, a child, the model file and a missing vital:

```python
import math
import tempfile
from fractions import Fraction

import duckdb
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from harmonifl import cds, cohort, fl, synth
from harmonifl.adapters import fhir
from harmonifl.network import build_network
from harmonifl.omop import load_source_to_concept_map
from harmonifl.vocab import MEASURES, Vocabulary

work = tempfile.TemporaryDirectory()  # the hospitals' databases and the model file, removed at the end
tables = synth.generate(synth.SynthConfig(seed=1, regions={"Midwest": 3, "West": 3}, n_unknown_region=0,
                                          stays_per_hospital=(150, 250)))  # section 4's six hospitals
nodes = []
for i in build_network(tables, work.name, fhir_regions=()):
    con = duckdb.connect(i.db_path, read_only=True)
    nodes.append(fl.Node(i, cohort.build(con, Vocabulary())))
    con.close()

# A released model, saved the way the suite saves E5's (here 3 rounds, no DP, no recalibration)
res = fl.run(nodes, fl.FLConfig(mode="hier", rounds=3, secagg="regional"))
fl.save_model(f"{work.name}/model.npz", res, {"artifact_id": "guide-hier", "hospitals": len(nodes),
                                              "epsilon_max": None, "delta": None, "unit_of_privacy": "patient"})
client = TestClient(cds.create_app(f"{work.name}/model.npz"))
service = client.get("/cds-services").json()["services"][0]
print(service["hook"], service["id"], "prefetch:", ", ".join(service["prefetch"]))

# One patient as an EHR would send her: an ICU encounter inside a hospital stay, and her observations
t0 = pd.Timestamp("2024-01-10 08:00", tz="UTC")
patient = {"resourceType": "Patient", "id": "p1", "gender": "female", "birthDate": "1950-04-02"}
encounter = {"resourceType": "Encounter", "id": "icu1", "partOf": {"reference": "Encounter/hosp1"},
             "period": {"start": t0.isoformat()}}


def obs(code, value, unit, hours, status="final", system="http://loinc.org"):
    return {"resourceType": "Observation", "status": status, "code": {"coding": [{"system": system, "code": code}]},
            "valueQuantity": {"value": value, "code": unit},
            "effectiveDateTime": (t0 + pd.Timedelta(hours=hours)).isoformat()}


observations = [
    obs("8867-4", 112, "/min", 1), obs("8867-4", 96, "/min", 20),                  # heart rate, twice
    obs("8480-6", 88, "mm[Hg]", 1), obs("8462-4", 50, "mm[Hg]", 1), obs("8478-0", 63, "mm[Hg]", 1),
    obs("9279-1", 24, "/min", 2), obs("59408-5", 93, "%", 2),                     # respiratory rate, SpO2
    obs("8310-5", 100.4, "[degF]", 3),                                             # temperature in Fahrenheit
    obs("2160-0", 150, "umol/L", 4), obs("2160-0", 1.4, "mg/dL", 26),             # creatinine; the 2nd after hour 24
    obs("2345-7", 900, "mg/dL", 4, status="entered-in-error"),                     # a glucose entered in error
    obs("LACT", 4.1, "mmol/L", 4, system=fhir.LOCAL_SYSTEM),                       # lactate under a local code
]


def request(pat, obs_list, hours):
    return {"hook": "patient-view", "hookInstance": "guide",
            "context": {"patientId": pat["id"], "now": (t0 + pd.Timedelta(hours=hours)).isoformat()},
            "prefetch": {"patient": pat, "encounter": encounter,
                         "observations": {"resourceType": "Bundle", "entry": [{"resource": o} for o in obs_list]}}}


url = f"/cds-services/{cds.SERVICE_ID}"
df, info = cds.features_from_fhir(patient, observations, encounter)
print(info)
print({k: round(float(df[k].iloc[0]), 3) for k in ("age", "heart_rate_mean", "temperature_max", "creatinine_max",
                                                   "glucose_missing", "lactate_missing")})
for hours in (3, 30):
    card = client.post(url, json=request(patient, observations, hours)).json()["cards"][0]
    print(f"hour {hours}: {card['indicator']}: {card['summary']}")
print(card["detail"])

# What the training ingest does with the local lactate code, and who else the card scores
stcm = load_source_to_concept_map(Vocabulary())
local = stcm[stcm.source_vocabulary_id == "LOCAL_FHIR"].set_index("source_code").key
print("adapters.fhir.to_omop reads LACT as", local["LACT"])
child = {**patient, "id": "p2", "birthDate": "2014-04-02"}
card = client.post(url, json=request(child, observations, 30)).json()["cards"][0]
print("born 2014, age", cds.features_from_fhir(child, observations, encounter)[0].age[0], "->", card["summary"])

# The model file, and what its normalisation statistics give away
model = fl.load_model(f"{work.name}/model.npz")
print("model file:", np.load(f"{work.name}/model.npz").files)
flags = [fl.FEATURES.index("male")] + [fl.FEATURES.index(f"{m.key}_missing") for m in MEASURES]
shares = [Fraction(float(model["mean"][j])).limit_denominator(100_000) for j in flags]
n = math.lcm(*(s.denominator for s in shares))
lactate = 1 + [m.key for m in MEASURES].index("lactate")
print("from the file alone:", n, "training patients,", int(shares[0] * n), "male,", int(shares[lactate] * n),
      "without a lactate")
train = np.vstack([nd.raw["train"] for nd in nodes])  # the hospitals' own training rows, to compare with
print("in the hospitals:   ", len(train), "training patients,", int(train[:, flags[0]].sum()), "male,",
      int(train[:, flags[lactate]].sum()), "without a lactate")

# A vital every training patient had: its missing flag's SD is 1e-6, so a patient without it is scaled to the clip
no_spo2 = [o for o in observations if o["code"]["coding"][0]["code"] != "59408-5"]
df2, _ = cds.features_from_fhir(patient, no_spo2, encounter)
j = fl.FEATURES.index("spo2_missing")
z = np.clip(np.nan_to_num((fl._transform(df2) - model["mean"]) / model["std"], nan=0.0), -6, 6)
print(f"spo2_missing: mean {model['mean'][j]:g}, SD {model['std'][j]:g}, scaled {z[0, j]:g}")
print(f"risk with SpO2 {fl.score_frame(model, df)[0]:.3f}, without {fl.score_frame(model, df2)[0]:.3f},"
      f" with its values but the flag set {fl.score_frame(model, df.assign(spo2_missing=1.0))[0]:.3f}")
```

Output:

```text
patient-view harmonifl-icu-mortality prefetch: patient, encounter, observations
{'t0': '2024-01-10 08:00:00', 'anchor': 'ICU encounter', 'observations_used': 9, 'measures_present': 8, 'window_hours': 24}
{'age': 74.0, 'heart_rate_mean': 104.0, 'temperature_max': 38.0, 'creatinine_max': 1.696, 'glucose_missing': 1.0, 'lactate_missing': 1.0}
hour 3: info: ICU mortality risk available from 2024-01-11 08:00 UTC (after 24 h in the ICU)
hour 30: warning: ICU mortality risk 28% (research prototype, not for clinical use)
**Estimated in-hospital mortality risk: 27.7%**

- Inputs: 8 of 18 measurements, 9 observations in the first 24 h of the ICU stay (from 2024-01-10 08:00:00).
- Model: logreg trained across 6 hospitals by hierarchical federated learning with secure aggregation and no differential privacy (`guide-hier`).
- Research prototype: not validated for clinical use; trained on data that may not represent this patient population.
adapters.fhir.to_omop reads LACT as lactate
born 2014, age 10.0 -> ICU mortality risk 25% (research prototype, not for clinical use)
model file: ['weights', 'mean', 'std', 'meta']
from the file alone: 593 training patients, 339 male, 296 without a lactate
in the hospitals:    593 training patients, 339 male, 296 without a lactate
spo2_missing: mean 0, SD 1e-06, scaled 6
risk with SpO2 0.277, without 0.318, with its values but the flag set 0.428
```

What it shows:

- Discovery offers one service, for `patient-view`, and asks the EHR to send the patient, the encounter and the observations with it.
- Of the twelve observations the card used nine: both heart rates, the three pressures, the respiratory rate, the SpO2, the temperature and the first creatinine. 100.4 °F became 38.0 °C, and 150 µmol/L of creatinine became 1.696 mg/dL, as in section 1. The creatinine at hour 26 falls after the window, the glucose was entered in error, and the lactate came under a local code, which the card doesn't read, so glucose and lactate count as missing. That leaves 8 of 18 measurements. The encounter's `partOf` made its start the ICU admission.
- At hour 3 the card gives no risk, only when it will: at hour 24. At hour 30 it gives 27.7%, a warning (10% to 30%), and names the model: logistic regression, 6 hospitals, no DP, its artifact id.
- The training ingest reads the same local code as lactate: `adapters.fhir.to_omop` looks a code without LOINC up in the source-to-concept map. By default `harmonifl.network.build_network` has the first hospital in the West send FHIR with its lactates and creatinines under local codes, so its patients trained with both, while at its bedside the card would count both as missing. Discovery's Observation search asks for LOINC codes only, so an EHR wouldn't even send them.
- A girl born in 2014 gets a risk too. Her age is 10 by the year difference (she is 9 on 10 January 2024; training counts age the same way), and the card checks none of the cohort's rules.
- The file holds the weights, the network's means and SDs, and the provenance. The mean of a 0/1 feature is an exact fraction of the training patients, so the file alone gives counts: here the least common multiple of the 19 fractions' denominators is the network's 593 training patients, and the shares give 339 men and 296 patients without a lactate in their first 24 hours, the hospitals' exact numbers.
- Every training patient had an SpO2, so its missing flag is 0 for all of them, its SD is the variance floor's 1e-6 (section 4), and a patient without one is scaled to the clip, 6. Without DP the flag's weight never moved from its random start, since the flag was 0 for every training patient. With her SpO2 values kept and only the flag set, her risk is 42.8% instead of 27.7%. Leaving the SpO2 out altogether also puts its values at the network's mean, which here pulls the risk back to 31.8%; how far the flag moves it depends on the random start ([docs/13](13-known-gaps.md#model-and-evaluation)).

**What it does not protect.**

- **It doesn't check who asks.** `harmonifl serve` listens on 127.0.0.1 only, and the service checks no token or certificate and accepts calls from any web page's origin, so that browser-based EHR simulators can call it. Any program on the machine gets a risk for any request, requests and cards travel as plain HTTP, and an EHR on another machine would need something in front of the service that HarmoniFL doesn't provide. With E5's model, which has no DP, the risks it answers are as open to membership inference as the model itself (section 7).
- **Its features match training only when the EHR codes as the training data did.** It reads LOINC codings only, where the training ingest also maps a hospital's local codes, so at the synthetic network's local-code hospital lactate and creatinine are missing at the bedside (the example). It also takes a quantity's `unit` when its `code` is missing, which the training ingest doesn't, so such a value counts at the bedside, while in training it kept unit concept 0 and stayed out of the features. A missing value becomes the network's mean, as in training, but a vital that every training patient had gets a missing flag scaled to the clip (the example). `test_cds_hooks_card_matches_federated_cohort_features` renders LOINC codes only, so it can't see the first of these ([docs/13](13-known-gaps.md#decision-support-doc)).
- **It scores patients the model never saw.** The cohort holds adults on their first ICU stay with at least 24 hours in the ICU (section 3). The card checks none of these: it gives a risk for a child (the example), for a readmission, and for a patient who left the ICU before hour 24, from whatever observations fall in the 24 hours ([docs/13](13-known-gaps.md#decision-support-doc)).
- **The model file holds more than the guarantee the card states.** DP-SGD's guarantee covers the weights. The file also holds the network's normalisation means and SDs, which aren't DP: exact fractions that give the network's numbers of training patients, of men and of patients missing each measurement (the example), and a measurement that only one training patient had would give that patient's own values. The suite's ledger records the normalisation as a release without DP (section 8), but anyone with the file, such as every EHR team that runs the service, can read them without it ([docs/13](13-known-gaps.md#privacy-doc)).
- **Every hospital gets the network's intercept.** E13 asks what a hospital's own intercept repairs ([docs/21](21-calibration-study.md)), but `harmonifl.fl.local_intercepts` keeps it inside the hospital, the suite sets it aside before saving a model, and the file has room for one model. So the card can't use the repair E13 studies ([docs/13](13-known-gaps.md#decision-support-doc)).
- **It isn't validated.** The model was trained on synthetic data and the thresholds are illustrative, as the card says. A risk of death is rarely what a clinician acts on ([docs/11](11-cds-hooks.md#known-gaps), #20).
