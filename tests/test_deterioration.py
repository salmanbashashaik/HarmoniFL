import duckdb
import pandas as pd
from harmonifl.deterioration import build, relabel
from harmonifl.vocab import Vocabulary


def test_landmark_and_early_discharge():
    t = pd.Timestamp("2020-01-01")
    frame = pd.DataFrame({"t0": t, "visit_detail_id": range(7), "label": 1,
                          "death_datetime": t + pd.to_timedelta([24, 25, 36, 37, None, None, 32], unit="h")})
    ends = pd.DataFrame({"visit_detail_id": range(7),
                         "visit_end_datetime": t + pd.to_timedelta([24, 25, 36, 40, 30, 36, 30], unit="h")})
    assert relabel(frame, ends).set_index("visit_detail_id").label.to_dict() == {1: 1, 2: 1, 3: 0, 5: 0}


def test_synthetic_database(network, frames):
    node = network[0]
    with duckdb.connect(node.db_path, read_only=True) as con:
        actual = build(con, Vocabulary())
    assert 0 < len(actual) <= len(frames[node.hospital_id])
    assert actual.columns.equals(frames[node.hospital_id].columns)
