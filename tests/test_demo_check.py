import pytest
from pathlib import Path
from runpy import run_path

_script = run_path(str(Path(__file__).resolve().parents[1] / "scripts/check_demo.py"))
validate = _script["validate"]


def test_demo_needs_all_tables_and_fresh_output(tmp_path):
    with pytest.raises(ValueError, match="vitalPeriodic"):
        validate(tmp_path, tmp_path / "new")
    with pytest.raises(ValueError, match="new private"):
        validate(tmp_path, tmp_path)
