"""Concept registry: the ~20 standard concepts HarmoniFL uses, plus unit normalization.

Measurement concepts are keyed by LOINC code and units by UCUM code, which is how they are
looked up in Athena's CONCEPT.csv (vocabulary_id + concept_code). Until the team downloads
Athena vocabularies, every concept gets a deterministic *local* concept_id in the
2,000,000,000+ range that OMOP reserves for site-specific concepts. `load_athena` swaps them
for the real standard concept_ids without touching any other code.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

import pandas as pd

LOCAL_ID_BASE = 2_000_000_000


@dataclass(frozen=True)
class Measure:
    key: str
    loinc: str
    name: str
    ucum: str
    plausible: tuple[float, float]  # in the canonical UCUM unit


MEASURES = [
    Measure("creatinine", "2160-0", "Creatinine [Mass/volume] in Serum or Plasma", "mg/dL", (0.1, 25)),
    Measure("bun", "3094-0", "Urea nitrogen [Mass/volume] in Serum or Plasma", "mg/dL", (1, 250)),
    Measure("sodium", "2951-2", "Sodium [Moles/volume] in Serum or Plasma", "mmol/L", (100, 190)),
    Measure("potassium", "2823-3", "Potassium [Moles/volume] in Serum or Plasma", "mmol/L", (1, 10)),
    Measure("glucose", "2345-7", "Glucose [Mass/volume] in Serum or Plasma", "mg/dL", (10, 2000)),
    Measure("wbc", "6690-2", "Leukocytes [#/volume] in Blood by Automated count", "10*3/uL", (0.1, 300)),
    Measure("hemoglobin", "718-7", "Hemoglobin [Mass/volume] in Blood", "g/dL", (2, 25)),
    Measure("hematocrit", "4544-3", "Hematocrit [Volume Fraction] of Blood by Automated count", "%", (5, 75)),
    Measure("platelets", "777-3", "Platelets [#/volume] in Blood by Automated count", "10*3/uL", (1, 2000)),
    Measure("bicarbonate", "1963-8", "Bicarbonate [Moles/volume] in Serum or Plasma", "mmol/L", (2, 60)),
    Measure("lactate", "2524-7", "Lactate [Moles/volume] in Serum or Plasma", "mmol/L", (0.1, 30)),
    Measure("heart_rate", "8867-4", "Heart rate", "/min", (10, 300)),
    Measure("resp_rate", "9279-1", "Respiratory rate", "/min", (2, 80)),
    Measure("spo2", "59408-5", "Oxygen saturation in Arterial blood by Pulse oximetry", "%", (40, 100)),
    Measure("temperature", "8310-5", "Body temperature", "Cel", (25, 45)),
    Measure("sbp", "8480-6", "Systolic blood pressure", "mm[Hg]", (30, 300)),
    Measure("dbp", "8462-4", "Diastolic blood pressure", "mm[Hg]", (10, 200)),
    Measure("mbp", "8478-0", "Mean blood pressure", "mm[Hg]", (20, 250)),
]
BY_KEY = {m.key: m for m in MEASURES}
BY_LOINC = {m.loinc: m for m in MEASURES}

# Source unit spelling -> (canonical UCUM, scale, offset): canonical = value * scale + offset.
UNIT_CONVERSIONS: dict[str, dict[str, tuple[str, float, float]]] = {
    "creatinine": {"mg/dL": ("mg/dL", 1, 0), "umol/L": ("mg/dL", 1 / 88.42, 0), "µmol/L": ("mg/dL", 1 / 88.42, 0)},
    "bun": {"mg/dL": ("mg/dL", 1, 0), "mmol/L": ("mg/dL", 2.8, 0)},
    "glucose": {"mg/dL": ("mg/dL", 1, 0), "mmol/L": ("mg/dL", 18.016, 0)},
    "sodium": {"mmol/L": ("mmol/L", 1, 0), "mEq/L": ("mmol/L", 1, 0)},
    "potassium": {"mmol/L": ("mmol/L", 1, 0), "mEq/L": ("mmol/L", 1, 0)},
    "bicarbonate": {"mmol/L": ("mmol/L", 1, 0), "mEq/L": ("mmol/L", 1, 0)},
    "lactate": {"mmol/L": ("mmol/L", 1, 0), "mg/dL": ("mmol/L", 1 / 9.008, 0)},
    "wbc": {"K/mcL": ("10*3/uL", 1, 0), "10*3/uL": ("10*3/uL", 1, 0), "10*9/L": ("10*3/uL", 1, 0)},
    "platelets": {"K/mcL": ("10*3/uL", 1, 0), "10*3/uL": ("10*3/uL", 1, 0), "10*9/L": ("10*3/uL", 1, 0)},
    "hemoglobin": {"g/dL": ("g/dL", 1, 0), "g/L": ("g/dL", 0.1, 0)},
    "hematocrit": {"%": ("%", 1, 0), "L/L": ("%", 100, 0)},
    "temperature": {"Cel": ("Cel", 1, 0), "C": ("Cel", 1, 0), "[degF]": ("Cel", 5 / 9, -32 * 5 / 9)},
    "heart_rate": {"/min": ("/min", 1, 0)},
    "resp_rate": {"/min": ("/min", 1, 0)},
    "spo2": {"%": ("%", 1, 0)},
    "sbp": {"mm[Hg]": ("mm[Hg]", 1, 0)},
    "dbp": {"mm[Hg]": ("mm[Hg]", 1, 0)},
    "mbp": {"mm[Hg]": ("mm[Hg]", 1, 0)},
}

# The OMB race and ethnicity categories by their CDC Race & Ethnicity codes (what US Core's ombCategory
# carries), with the OMOP standard concept for each, as in the HL7 FHIR-to-OMOP guide.
OMB_RACE = {"1002-5": (8657, "American Indian or Alaska Native"), "2028-9": (8515, "Asian"),
            "2054-5": (8516, "Black or African American"),
            "2076-8": (8557, "Native Hawaiian or Other Pacific Islander"), "2106-3": (8527, "White")}
OMB_ETHNICITY = {"2135-2": (38003563, "Hispanic or Latino"), "2186-5": (38003564, "Not Hispanic or Latino")}

# Non-measurement standard concepts. These ids are widely used OMOP standard concepts;
# `verify_standard_ids` checks their names against your Athena download.
STANDARD = {
    "gender_male": (8507, "MALE"),
    "gender_female": (8532, "FEMALE"),
    "race_more_than_one": (1546847, "More than one race"),
    **{f"omb_{code}": concept for code, concept in (OMB_RACE | OMB_ETHNICITY).items()},
    "visit_inpatient": (9201, "Inpatient Visit"),
    "visit_icu": (32037, "Intensive Care"),
    "type_ehr": (32817, "EHR"),
}


def _local_ids() -> dict[tuple[str, str], int]:
    codes = [("LOINC", m.loinc) for m in MEASURES]
    codes += sorted({("UCUM", u) for m in MEASURES for u in [m.ucum]})
    return {c: LOCAL_ID_BASE + i + 1 for i, c in enumerate(codes)}


class Vocabulary:
    """Maps (vocabulary_id, concept_code) -> concept_id; local ids until Athena is loaded."""

    def __init__(self) -> None:
        self.ids = _local_ids()
        self.source = "local-stub"

    def measure_id(self, key: str) -> int:
        return self.ids[("LOINC", BY_KEY[key].loinc)]

    def unit_id(self, ucum: str) -> int:
        return self.ids[("UCUM", ucum)]

    def concept_table(self) -> pd.DataFrame:
        rows = []
        for (vocab, code), cid in self.ids.items():
            name = BY_LOINC[code].name if vocab == "LOINC" else code
            domain = "Measurement" if vocab == "LOINC" else "Unit"
            rows.append((cid, name, domain, vocab, code, "S"))
        for cid, name in STANDARD.values():
            rows.append((cid, name, "Standard", "OMOP", name, "S"))
        return pd.DataFrame(rows, columns=["concept_id", "concept_name", "domain_id", "vocabulary_id",
                                           "concept_code", "standard_concept"])

    def load_athena(self, concept_csv: str | pathlib.Path) -> list[tuple[str, str]]:
        """Replace local ids with Athena standard ids. Returns codes that were not found."""
        local = _local_ids()
        lookup = {}
        for chunk in pd.read_csv(concept_csv, sep="\t", dtype=str, chunksize=100_000,
                                 keep_default_na=False, quoting=3):
            for row in chunk[chunk.standard_concept == "S"].itertuples():
                key = (row.vocabulary_id, row.concept_code)
                if key not in local or getattr(row, "invalid_reason", ""):
                    continue
                cid = int(row.concept_id)
                if cid <= 0 or lookup.setdefault(key, cid) != cid:
                    raise ValueError(f"Invalid or ambiguous Athena mapping for {key}")
        missing = [c for c in local if c not in lookup]
        self.ids = {**local, **lookup}
        self.source = f"athena:{pathlib.Path(concept_csv).name}"
        return missing


def verify_standard_ids(concept_csv: str | pathlib.Path) -> dict[str, bool]:
    athena = pd.read_csv(concept_csv, sep="\t", dtype=str, usecols=["concept_id", "concept_name"])
    names = dict(zip(athena.concept_id.astype(int), athena.concept_name))
    return {k: names.get(cid, "").lower() == name.lower() for k, (cid, name) in STANDARD.items()}


def normalize(key: str, value, unit: str):
    """Convert a value to the canonical unit. Returns (value, ucum) or (None, None) if unknown unit."""
    conv = UNIT_CONVERSIONS[key].get(unit)
    if conv is None:
        return None, None
    ucum, scale, offset = conv
    return value * scale + offset, ucum
