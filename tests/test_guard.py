import importlib.util
import pathlib
import shutil
import subprocess
import sys

GUARD = pathlib.Path(__file__).parents[1] / "scripts/check_no_data.py"
spec = importlib.util.spec_from_file_location("guard", GUARD)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def test_guard_blocks_data_files():
    assert guard.offending(["data/patient.csv.gz", "runs/x/omop.duckdb", "vitalPeriodic.parquet"])
    assert not guard.offending(["harmonifl/fl.py", "README.md", "harmonifl/mappings/source_to_concept_map.csv"])


def test_guard_checks_the_files_it_is_given():
    run = lambda *paths: subprocess.run([sys.executable, str(GUARD), *paths], capture_output=True, text=True)
    assert run("README.md", "data/patient.csv.gz").returncode == 1
    assert run("README.md", "harmonifl/fl.py").returncode == 0


def test_guard_works_as_the_documented_pre_commit_hook(tmp_path):
    """CONTRIBUTING.md's one-line install: the hook must run, block a data file and let code through."""
    shutil.copy2(GUARD, tmp_path / "check_no_data.py")  # keeps the executable bit, as a clone does
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], capture_output=True, text=True)
    git("init", "-q")
    git("config", "user.email", "test@example.org")
    git("config", "user.name", "test")
    (tmp_path / ".git/hooks/pre-commit").symlink_to("../../check_no_data.py")
    (tmp_path / "fl.py").write_text("x = 1\n")
    git("add", "fl.py", "check_no_data.py")
    ok = git("commit", "-qm", "code")
    assert ok.returncode == 0, ok.stderr
    (tmp_path / "patient.csv").write_text("a,b\n")
    git("add", "patient.csv")
    blocked = git("commit", "-qm", "data")
    assert blocked.returncode != 0 and "BLOCKED patient.csv" in blocked.stderr, blocked.stderr
