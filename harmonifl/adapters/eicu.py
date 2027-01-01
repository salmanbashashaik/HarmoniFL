"""eICU-CRD schema -> OMOP CDM 5.4 subset, for one hospital node.

Works on the synthetic fixture, the open eICU demo and (locally only) credentialed eICU-CRD.
Design decisions worth explaining in the report:
- eICU has no calendar dates, only minute offsets from ICU admission. Each hospital stay is
  anchored at Jan 1 of its discharge year plus a deterministic shift; offsets are applied on top.
- Vital-sign columns carry implicit units (bpm, %, Celsius, mmHg). A site that silently records
  Fahrenheit cannot be caught by unit checks, only by plausibility checks in the DQ gate.
- Unmapped lab names are kept with concept_id 0 so mapping coverage can be measured.
- A diagnosis entry gets one row for each group in `diagnoses.py` it belongs to, or one row with concept_id 0.
- eICU records race and ethnicity in one `ethnicity` field. Each value maps to the OMB category it names; the
  half it doesn't name (a Hispanic patient's race, everyone else's ethnicity) stays concept 0, unknown.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .. import vocab as V
from ..diagnoses import groups_of
from ..omop import person_id

VITAL_PERIODIC = ["heartrate", "respiration", "sao2", "temperature", "systemicsystolic",
                  "systemicdiastolic", "systemicmean"]
VITAL_APERIODIC = ["noninvasivesystolic", "noninvasivediastolic", "noninvasivemean"]
# Every column the real-data path (`harmonifl harmonize-eicu`) reads; `harmonifl preflight-eicu` checks them.
# Only counts by diagnosis need `diagnosis`, so a hospital can leave that file out.
COLUMNS = {
    "hospital": ["hospitalid", "region", "teachingstatus", "numbedscategory"],
    "patient": ["patientunitstayid", "patienthealthsystemstayid", "uniquepid", "hospitalid", "gender", "age",
                "ethnicity", "hospitaladmitoffset", "hospitaldischargeyear", "hospitaldischargeoffset",
                "hospitaldischargelocation", "hospitaldischargestatus", "unitdischargeoffset"],
    "lab": ["patientunitstayid", "labresultoffset", "labname", "labresult", "labmeasurenamesystem"],
    "vitalPeriodic": ["patientunitstayid", "observationoffset", *VITAL_PERIODIC],
    "vitalAperiodic": ["patientunitstayid", "observationoffset", *VITAL_APERIODIC],
    "diagnosis": ["patientunitstayid", "diagnosisoffset", "diagnosisstring", "icd9code"],
}
OPTIONAL = ("diagnosis",)
IMPLICIT_VITAL_UNITS = {"heart_rate": "/min", "resp_rate": "/min", "spo2": "%", "temperature": "Cel",
                        "sbp": "mm[Hg]", "dbp": "mm[Hg]", "mbp": "mm[Hg]"}
GENDER = {"Male": V.STANDARD["gender_male"][0], "Female": V.STANDARD["gender_female"][0]}
# The OMB category each eICU `ethnicity` value names: a race, or for "Hispanic" an ethnicity (see above).
EICU_RACE = {"Caucasian": "2106-3", "African American": "2054-5", "Asian": "2028-9", "Native American": "1002-5"}
EICU_ETHNICITY = {"Hispanic": "2135-2"}
# eICU's usual unit per lab, assumed only when labmeasurenamesystem is empty. The original (empty)
# unit_source_value is kept, and plausibility checks in the DQ gate catch a wrong assumption.
EICU_DEFAULT_LAB_UNITS = {"creatinine": "mg/dL", "BUN": "mg/dL", "sodium": "mmol/L", "potassium": "mmol/L",
                          "glucose": "mg/dL", "WBC x 1000": "K/mcL", "Hgb": "g/dL", "Hct": "%",
                          "platelets x 1000": "K/mcL", "bicarbonate": "mmol/L", "lactate": "mmol/L"}
OMOP_TYPE_EHR = V.STANDARD["type_ehr"][0]


def stay_times(patient: pd.DataFrame) -> pd.DataFrame:
    """Absolute admission/discharge times for each ICU stay (shared with the FHIR renderer).

    eICU gives only the discharge year, so the order of a patient's hospital stays within one
    year is unknown. A stay that ended in death goes last in its year, because nobody is admitted
    after dying; the others go by patienthealthsystemstayid, which need not be chronological.
    Stays are placed 120 days apart after a per-patient shift.
    """
    hss = patient.patienthealthsystemstayid.astype(int)
    year_int = patient.hospitaldischargeyear.fillna(2014).astype(int)
    died = (patient.hospitaldischargestatus == "Expired").astype(int).groupby(hss).transform("max")
    rank = ((year_int * 10 + died) * 10**10 + hss).groupby(patient.uniquepid).rank(method="dense").astype(int) - 1
    shift = patient.uniquepid.map(lambda u: int(hashlib.md5(str(u).encode()).hexdigest()[:6], 16) % 120) + 120 * rank
    hosp_admit = pd.to_datetime(year_int.astype(str) + "-01-01") + pd.to_timedelta(shift, unit="D")
    unit_admit = hosp_admit - pd.to_timedelta(patient.hospitaladmitoffset, unit="min")
    return pd.DataFrame({
        "patientunitstayid": patient.patientunitstayid.values,
        "person_id": patient.uniquepid.map(person_id).values,
        "hss": hss.values,
        "hosp_admit": hosp_admit.values,
        "hosp_discharge": (unit_admit + pd.to_timedelta(patient.hospitaldischargeoffset, unit="min")).values,
        "unit_admit": unit_admit.values,
        "unit_discharge": (unit_admit + pd.to_timedelta(patient.unitdischargeoffset, unit="min")).values,
    })


def _age_years(age: pd.Series) -> pd.Series:
    return pd.to_numeric(age.astype(str).str.replace("> 89", "90", regex=False), errors="coerce")


def _omb_concepts(source: pd.Series, categories: dict[str, str], omb: dict[str, tuple[int, str]]) -> pd.Series:
    """eICU ethnicity strings -> OMOP concepts of their OMB categories; 0 for a string with none."""
    return source.map({s: omb[code][0] for s, code in categories.items()}).fillna(0).astype(int)


def normalize_values(keys: pd.Series, values: pd.Series, units: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Vectorised unit normalisation. Unknown units keep the raw value and get no canonical unit."""
    out_val = values.astype(float).copy()
    out_unit = pd.Series(None, index=values.index, dtype=object)
    frame = pd.DataFrame({"k": keys, "u": units.fillna("")})
    # Keep unmapped codes in the output for the quality gate. Some pandas
    # versions include NaN keys in GroupBy.groups even with dropna=True.
    for (key, unit), idx in frame.dropna(subset=["k"]).groupby(["k", "u"]).groups.items():
        v, ucum = V.normalize(key, values.loc[idx].astype(float), unit)
        if ucum is not None:
            out_val.loc[idx] = v
            out_unit.loc[idx] = ucum
    return out_val, out_unit


def to_omop(tables: dict[str, pd.DataFrame], vocab: V.Vocabulary, stcm: pd.DataFrame) -> dict[str, pd.DataFrame]:
    patient = tables["patient"].copy()
    age = _age_years(patient.age)
    patient = patient[age.notna()]  # year_of_birth is required by the CDM
    age = age[age.notna()]
    times = stay_times(patient)
    hospital = tables["hospital"].iloc[0]

    first = patient.assign(person_id=times.person_id.values).drop_duplicates("uniquepid")
    person = pd.DataFrame({
        "person_id": first.person_id,
        "gender_concept_id": first.gender.map(GENDER).fillna(0).astype(int),
        "year_of_birth": (first.hospitaldischargeyear.fillna(2014).astype(int) - age.loc[first.index]).astype(int),
        "race_concept_id": _omb_concepts(first.ethnicity, EICU_RACE, V.OMB_RACE),
        "ethnicity_concept_id": _omb_concepts(first.ethnicity, EICU_ETHNICITY, V.OMB_ETHNICITY),
        "care_site_id": int(hospital.hospitalid),
        "person_source_value": first.uniquepid, "gender_source_value": first.gender,
        "race_source_value": first.ethnicity,
    })

    hs = times.assign(loc=patient.hospitaldischargelocation.values,
                      status=patient.hospitaldischargestatus.values).drop_duplicates("hss")
    visit = pd.DataFrame({
        "visit_occurrence_id": hs.hss, "person_id": hs.person_id,
        "visit_concept_id": V.STANDARD["visit_inpatient"][0],
        "visit_start_date": hs.hosp_admit.dt.date, "visit_start_datetime": hs.hosp_admit,
        "visit_end_date": hs.hosp_discharge.dt.date, "visit_end_datetime": hs.hosp_discharge,
        "visit_type_concept_id": OMOP_TYPE_EHR, "care_site_id": int(hospital.hospitalid),
        "visit_source_value": hs.hss.astype(str),
        "discharged_to_source_value": hs["loc"].where(hs["loc"].notna() & (hs["loc"] != ""), None),
    })
    detail = pd.DataFrame({
        "visit_detail_id": times.patientunitstayid, "person_id": times.person_id,
        "visit_detail_concept_id": V.STANDARD["visit_icu"][0],
        "visit_detail_start_date": times.unit_admit.dt.date, "visit_detail_start_datetime": times.unit_admit,
        "visit_detail_end_date": times.unit_discharge.dt.date, "visit_detail_end_datetime": times.unit_discharge,
        "visit_detail_type_concept_id": OMOP_TYPE_EHR, "care_site_id": int(hospital.hospitalid),
        "visit_detail_source_value": times.patientunitstayid.astype(str), "visit_occurrence_id": times.hss,
    })
    dead = hs[hs.status == "Expired"].drop_duplicates("person_id")
    death = pd.DataFrame({"person_id": dead.person_id, "death_date": dead.hosp_discharge.dt.date,
                          "death_datetime": dead.hosp_discharge, "death_type_concept_id": OMOP_TYPE_EHR})

    measurement = pd.concat([_labs(tables["lab"], times, stcm), _vitals(tables, times, stcm)], ignore_index=True)
    measurement["measurement_concept_id"] = measurement.key.map(
        lambda k: vocab.measure_id(k) if isinstance(k, str) else 0).astype(int)
    measurement["unit_concept_id"] = measurement.ucum.map(
        lambda u: vocab.unit_id(u) if isinstance(u, str) else 0).astype(int)
    measurement.insert(0, "measurement_id", np.arange(len(measurement)) + 1)
    measurement["measurement_date"] = measurement.measurement_datetime.dt.date
    measurement["measurement_type_concept_id"] = OMOP_TYPE_EHR
    measurement = measurement.drop(columns=["key", "ucum"])

    care_site = pd.DataFrame({"care_site_id": [int(hospital.hospitalid)],
                              "care_site_name": [f"hospital {int(hospital.hospitalid)}"],
                              "care_site_source_value": [str(hospital.hospitalid)]})
    frames = {"care_site": care_site, "person": person, "visit_occurrence": visit, "visit_detail": detail,
              "measurement": measurement, "death": death}
    if "diagnosis" in tables:
        frames["condition_occurrence"] = _diagnoses(tables["diagnosis"], times, vocab)
    return frames


def conditions(entries: pd.DataFrame, vocab: V.Vocabulary) -> pd.DataFrame:
    """OMOP rows for diagnosis entries: one for each group an entry belongs to, or one with concept_id 0."""
    known = entries[["codes", "heading"]].drop_duplicates()
    known["group"] = [groups_of(codes, heading) or ("",) for codes, heading in known.itertuples(index=False)]
    rows = entries.merge(known.explode("group"), on=["codes", "heading"])
    return pd.DataFrame({
        "condition_occurrence_id": np.arange(len(rows)) + 1, "person_id": rows.person_id,
        "condition_concept_id": [vocab.diagnosis_id(g) if g else 0 for g in rows.group],
        "condition_start_date": rows.start.dt.date, "condition_start_datetime": rows.start,
        "condition_type_concept_id": OMOP_TYPE_EHR, "visit_occurrence_id": rows.visit_occurrence_id,
        "visit_detail_id": rows.visit_detail_id, "condition_source_value": rows.heading,
    })


def _diagnoses(diagnosis: pd.DataFrame, times: pd.DataFrame, vocab: V.Vocabulary) -> pd.DataFrame:
    d = diagnosis.merge(times[["patientunitstayid", "person_id", "hss", "unit_admit"]], on="patientunitstayid")
    return conditions(pd.DataFrame({
        "codes": d.icd9code.fillna("").astype(str), "heading": d.diagnosisstring.fillna("").astype(str),
        "person_id": d.person_id, "visit_occurrence_id": d.hss, "visit_detail_id": d.patientunitstayid,
        "start": d.unit_admit + pd.to_timedelta(d.diagnosisoffset, unit="min"),
    }), vocab)


def _labs(lab: pd.DataFrame, times: pd.DataFrame, stcm: pd.DataFrame) -> pd.DataFrame:
    m = stcm[stcm.source_vocabulary_id == "EICU_LAB"].set_index("source_code").key
    lab = lab.merge(times[["patientunitstayid", "person_id", "hss", "unit_admit"]], on="patientunitstayid")
    keys = lab.labname.map(m)
    units = lab.labmeasurenamesystem.where(lab.labmeasurenamesystem.notna() & (lab.labmeasurenamesystem != ""),
                                           lab.labname.map(EICU_DEFAULT_LAB_UNITS))
    value, ucum = normalize_values(keys, lab.labresult, units)
    return pd.DataFrame({
        "person_id": lab.person_id, "key": keys, "ucum": ucum,
        "measurement_datetime": lab.unit_admit + pd.to_timedelta(lab.labresultoffset, unit="min"),
        "value_as_number": value, "visit_occurrence_id": lab.hss, "visit_detail_id": lab.patientunitstayid,
        "measurement_source_value": lab.labname, "unit_source_value": lab.labmeasurenamesystem,
        "value_source_value": lab.labresult.astype(str),
    })


def _vitals(tables: dict[str, pd.DataFrame], times: pd.DataFrame, stcm: pd.DataFrame) -> pd.DataFrame:
    m = stcm[stcm.source_vocabulary_id == "EICU_VITAL"].set_index("source_code").key
    parts = []
    for table, cols in (("vitalPeriodic", VITAL_PERIODIC), ("vitalAperiodic", VITAL_APERIODIC)):
        df = tables[table]
        long = df.melt(id_vars=["patientunitstayid", "observationoffset"],
                       value_vars=[c for c in cols if c in df.columns], var_name="col").dropna(subset=["value"])
        parts.append(long)
    long = pd.concat(parts, ignore_index=True).merge(
        times[["patientunitstayid", "person_id", "hss", "unit_admit"]], on="patientunitstayid")
    keys = long.col.map(m)
    return pd.DataFrame({
        "person_id": long.person_id, "key": keys, "ucum": keys.map(IMPLICIT_VITAL_UNITS),
        "measurement_datetime": long.unit_admit + pd.to_timedelta(long.observationoffset, unit="min"),
        "value_as_number": long.value.astype(float), "visit_occurrence_id": long.hss,
        "visit_detail_id": long.patientunitstayid, "measurement_source_value": long.col,
        "unit_source_value": None, "value_source_value": long.value.astype(str),
    })
