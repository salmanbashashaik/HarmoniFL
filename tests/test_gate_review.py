import pytest
from pathlib import Path
from runpy import run_path

_script = run_path(str(Path(__file__).resolve().parents[1] / "scripts/gate_review.py"))
describe = _script["describe"]
sweep = _script["sweep"]


def test_failures_and_tradeoff():
    c = dict(critical=True, name="coverage", passed=False)
    d = describe({"private": dict(passed=False, checks=[c, c, dict(c, critical=False, name="other")])})
    assert d == {"sites": 1, "excluded": 1, "reasons": {"coverage": 1}}
    samples = [(.95, False), (.90, True)]
    assert [(r["clean_excluded"], r["faults_missed"]) for r in
            sweep(samples, [.90, .95, .99], higher_is_better=True)] == [(0, 1), (0, 0), (1, 0)]
    with pytest.raises(ValueError):
        sweep([(None, False), (.9, True)], [.95], higher_is_better=True)
