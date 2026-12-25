import pytest
from pathlib import Path
from runpy import run_path

_script = run_path(str(Path(__file__).resolve().parents[1] / "scripts/seed_review.py"))
compare = _script["compare"]
summarize = _script["summarize"]


def test_balanced_runs():
    rows = [dict(experiment="A", seed=i, auroc=i / 5) for i in range(5)]
    s = summarize(rows)
    assert s["A"]["mean"] == pytest.approx(.4)
    assert compare([s, s])["A"]["mean_range"] == 0
    for bad in (rows[:-1], rows + rows, rows + [dict(experiment="B", seed=1, auroc=None)]):
        with pytest.raises(ValueError):
            summarize(bad)
    with pytest.raises(ValueError):
        compare([s, {}])
