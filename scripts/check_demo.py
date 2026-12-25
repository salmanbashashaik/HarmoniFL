"""Run locally on the open demo only. Keep all generated data private."""
import argparse
import pathlib
import subprocess
import sys

TABLES = ("hospital", "patient", "lab", "vitalPeriodic", "vitalAperiodic")


def validate(source, out):
    root = pathlib.Path(__file__).resolve().parents[1]
    if out.resolve().is_relative_to(root) or out.exists() or out.is_symlink():
        raise ValueError("Choose a new private output directory outside the repository")
    missing = [name for name in TABLES if not (source / (name + ".csv.gz")).is_file()]
    if missing:
        raise ValueError("Missing compressed tables: " + ", ".join(missing))
    out.mkdir(mode=0o700, parents=True)
    with (out / "adapter.log").open("w") as log:
        result = subprocess.run(["harmonifl", "harmonize-eicu", "--eicu-dir", str(source),
                                 "--out", str(out), "--min-stays", "1"],
                                stdout=log, stderr=subprocess.STDOUT)
    return result.returncode == 0 and (out / "network").is_dir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    args = parser.parse_args()
    ok = validate(args.source, args.out)
    print("Demo adapter passed" if ok else "Demo failed. Inspect adapter.log locally.")
    sys.exit(0 if ok else 1)
