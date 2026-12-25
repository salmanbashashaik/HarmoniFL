"""Bounded-memory Athena hierarchy lookups on an authorized local export.

    v = Vocabulary()
    missing = v.load_athena(root / "CONCEPT.csv")
    parents = load_ancestors(root, [v.measure_id("glucose"), snomed_id])

Results are proper ancestors, nearest first. Missing concepts have no approved
substitutions. A graph relationship alone does not authorize a data release.
"""
import csv
from pathlib import Path

import pandas as pd


def _read(path, columns):
    return pd.read_csv(path, sep="\t", usecols=columns, quoting=csv.QUOTE_NONE,
                       dtype=str, keep_default_na=False, chunksize=100_000)


def load_ancestors(root: Path, descendants) -> dict[int, tuple[int, ...]]:
    requested = {int(i) for i in descendants}
    links = {i: {} for i in requested}
    columns = ["descendant_concept_id", "ancestor_concept_id", "min_levels_of_separation"]
    for batch in _read(root / "CONCEPT_ANCESTOR.csv", columns):
        batch = batch[batch.descendant_concept_id.isin({str(i) for i in requested})]
        for r in batch.itertuples():
            d, a = int(r.descendant_concept_id), int(r.ancestor_concept_id)
            distance = int(r.min_levels_of_separation)
            if d != a and distance > 0 and d > 0 and a > 0:
                links[d][a] = min(distance, links[d].get(a, distance))
    needed = {str(i) for i in requested.union(*links.values())}
    vocab = {}
    for batch in _read(root / "CONCEPT.csv", ["concept_id", "vocabulary_id", "standard_concept", "invalid_reason"]):
        for r in batch[batch.concept_id.isin(needed)].itertuples():
            if (r.vocabulary_id in ("LOINC", "SNOMED") and r.standard_concept in ("S", "C")
                    and not r.invalid_reason):
                vocab[int(r.concept_id)] = r.vocabulary_id
    return {d: tuple(a for a in sorted(edges, key=lambda a: (edges[a], a))
                     if d in vocab and vocab.get(a) == vocab[d]) for d, edges in links.items()}
