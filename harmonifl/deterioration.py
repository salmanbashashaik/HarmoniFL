"""Exploratory in-hospital death within 12 hours of the ICU hour-24 landmark.

Use build() instead of cohort.build() before creating a Node. No inference
about events after discharge. Only for data with reliable death timestamps.
"""
import pandas as pd

from . import cohort


def relabel(frame, discharge):
    rows = frame.merge(discharge, on="visit_detail_id", how="left", validate="one_to_one")
    start = rows.t0 + pd.Timedelta(hours=24)
    end = start + pd.Timedelta(hours=12)
    death = rows.death_datetime
    observed = rows.visit_end_datetime
    alive = death.isna() | (death > start)
    event = (death > start) & (death <= end) & (death <= observed)
    keep = alive & (event | (observed >= end))
    rows["label"] = event.astype(int)
    return rows.loc[keep, frame.columns].reset_index(drop=True)


def build(con, vocab):
    frame = cohort.build(con, vocab, cohort.CohortSpec())
    discharge = con.execute("""
        SELECT visit_detail_id, visit_end_datetime
        FROM visit_detail JOIN visit_occurrence USING (visit_occurrence_id)
    """).df()
    return relabel(frame, discharge)
