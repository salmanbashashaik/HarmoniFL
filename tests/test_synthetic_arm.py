import pandas as pd
import pytest

pytest.importorskip("opendp")
from harmonifl.ledger import Ledger
from harmonifl.synthetic_arm import compare, release


def test_same_splits_and_public_payload(frames, tmp_path):
    ledger = Ledger(tmp_path / "ledger")
    rows = compare(frames, ledger, epsilon=3, rounds=2)
    assert [r["experiment"] for r in rows] == ["central", "federated", "synthetic"]
    assert all(0 <= r["auroc"] <= 1 for r in rows)
    assert rows[-1]["bytes_up"] == len(frames) * 512 * 4
    events = [e for e in ledger.entries() if e["kind"] == "synthetic_release"]
    assert len(events) == len(frames) and ledger.verify()
    assert all(e["epsilon"] == pytest.approx(3.) for e in events)
    v = next(iter(frames.values()))
    with pytest.raises(ValueError):
        release(pd.concat([v, v]), 1, 3., ledger)
