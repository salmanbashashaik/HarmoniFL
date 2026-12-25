#!/usr/bin/env python3
"""Pre-commit guard: refuse to commit anything that looks like patient-level data.

The PhysioNet credentialed DUA forbids redistributing row-level (or derived row-level)
eICU/MIMIC data. Run it as a git pre-commit hook (it checks the staged files):

    ln -s ../../scripts/check_no_data.py .git/hooks/pre-commit

or on given files, e.g. a pull request's: python scripts/check_no_data.py $(git diff --name-only main...)
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

BLOCKED_SUFFIXES = (".csv", ".csv.gz", ".parquet", ".duckdb", ".ndjson", ".ndjson.gz", ".feather", ".pkl")
EICU_MIMIC_TABLES = {"patient", "lab", "vitalperiodic", "vitalaperiodic", "admissions", "chartevents", "labevents"}
MAX_BYTES = 2_000_000
ALLOWED_DIRS = ("harmonifl/mappings/",)  # code-to-concept maps are not patient data


def offending(paths: list[str]) -> list[str]:
    bad = []
    for p in paths:
        if p.startswith(ALLOWED_DIRS):
            continue
        path = pathlib.Path(p)
        name = path.name.lower()
        stem = name.split(".")[0]
        if name.endswith(BLOCKED_SUFFIXES) or stem in EICU_MIMIC_TABLES:
            bad.append(f"{p}: looks like a data file")
        elif path.exists() and path.stat().st_size > MAX_BYTES:
            bad.append(f"{p}: larger than {MAX_BYTES} bytes")
    return bad


def main(paths: list[str]) -> int:
    if not paths:  # as a pre-commit hook: the staged files
        paths = subprocess.run(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
            capture_output=True, text=True, check=True,
        ).stdout.split()
    bad = offending(paths)
    for line in bad:
        print(f"BLOCKED {line}", file=sys.stderr)
    if bad:
        print("Patient-level data must never be committed (PhysioNet DUA).", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
