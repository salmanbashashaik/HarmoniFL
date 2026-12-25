import os
from pathlib import Path
import subprocess


def test_seed_guard_and_cli(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/run_local_eicu.sh"
    fake = tmp_path / "harmonifl"
    fake.write_text('#!/bin/sh\necho "$@"\n[ "$1" != harmonize-eicu ] || '
                    '{ mkdir -p "$5/network"; echo eicu > "$5/network/SOURCE"; echo "[]" > "$5/network/registry.json"; }\n')
    fake.chmod(0o700)
    for name in ["hospital", "patient", "lab", "vitalPeriodic", "vitalAperiodic"]:
        (tmp_path / (name + ".csv.gz")).touch()

    def run(n, out):
        env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"], SEEDS=str(n))
        return subprocess.run(["bash", script, tmp_path, out], env=env, text=True, capture_output=True)

    assert run(3, tmp_path / "invalid").returncode == 2
    assert run(1, script.parent / "private").returncode != 0
    for n in (1, 5):
        result = run(n, tmp_path / str(n))
        assert result.returncode == 0
        assert f"--seeds {n} --no-faults --no-audits" in result.stdout
        assert f"calibration --out {tmp_path / str(n)} --seeds {n}" in result.stdout
        assert "already done" in run(n, tmp_path / str(n)).stdout
