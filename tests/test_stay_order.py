"""eICU gives only the discharge year, and its hospital stay ids need not be in date order."""
import duckdb
import pandas as pd

from harmonifl import dq, synth
from harmonifl.adapters.eicu import stay_times
from harmonifl.network import build_network
from harmonifl.vocab import Vocabulary


def reversed_ids(tables):
    """The same patients, with each one's hospital stay ids in reverse order."""
    p = tables["patient"]
    ids = p.groupby("uniquepid").patienthealthsystemstayid
    p["patienthealthsystemstayid"] = ids.transform(lambda s: sorted(s, reverse=True))
    return tables


def test_nobody_is_admitted_after_dying_whatever_the_stay_ids_say():
    p = reversed_ids(synth.generate(synth.SynthConfig(seed=3, multi_stay_rate=0.5)))["patient"]
    t = stay_times(p).assign(died=(p.hospitaldischargestatus == "Expired").values)
    last = t.groupby("person_id").hosp_admit.transform("max")
    same_year_pairs = p.groupby(["uniquepid", "hospitaldischargeyear"]).size().gt(1).sum()
    assert same_year_pairs > 50 and t.died.sum() > 50
    assert (t.hosp_admit == last)[t.died].all()


def test_one_admission_keeps_one_date_when_its_icu_rows_disagree_about_death():
    p = synth.generate(synth.SynthConfig(seed=3))["patient"]
    two = p[p.hospitaldischargestatus == "Expired"].head(1)
    p = pd.concat([two, two.assign(patientunitstayid=1, hospitaldischargestatus="Alive")])
    assert stay_times(p).hosp_admit.nunique() == 1


def test_reversed_stay_ids_do_not_fail_the_gate(tmp_path):
    cfg = synth.SynthConfig(seed=3, multi_stay_rate=0.5, stays_per_hospital=(150, 300))
    for i in build_network(reversed_ids(synth.generate(cfg)), tmp_path, fhir_regions=())[:4]:
        with duckdb.connect(i.db_path, read_only=True) as con:
            check = {c.name: c for c in dq.local_checks(con, Vocabulary())}["death_before_admission"]
        assert check.passed, check
