from pathlib import Path
from runpy import run_path

_script = run_path(str(Path(__file__).resolve().parents[1] / "scripts/cost_report.py"))
render = _script["render"]


def test_scope_and_missing_instrumentation():
    rows = [dict(experiment="E5", auroc=v, bytes_up=80, seconds=1) for v in (.6, .8)]
    report = render(dict(rows=rows, gate_excluded=["private"]), [
        dict(kind="refusal", request="stratified_count"), dict(kind="refusal", request="join study")])
    assert "| E5 | 2 | 0.7 | n/a | 80 | 1 |" in report
    assert "private" not in report and "supplied ledger — 1" in report
    assert "supplied ledger — n/a" in render(dict(rows=rows))
