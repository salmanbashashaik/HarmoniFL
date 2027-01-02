"""Recalculate the E13 comparison offline, or start a fresh synthetic study."""
import argparse
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "results/calibration_study_synthetic.md"


def paired_gaps(path, epsilon):
    rows = [line.strip("|").split("|") for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("| ")]
    row, = (r for r in rows if r[0].strip() == f"federated, eps={epsilon}" and r[1].strip() == "all")
    return tuple(float(row[i].split()[0]) for i in (2, 4, 6))


def rerun():
    from harmonifl import calstudy, synth

    out = Path("runs/e13-course")
    # Never reuse an existing network. The experiment can otherwise pick up a prior run.
    out.mkdir(parents=True, exist_ok=False)
    config = synth.SynthConfig(
        regions={"Midwest": 14, "South": 13, "West": 8, "Northeast": 4},
        n_unknown_region=1, stays_per_hospital=(500, 3000), seed=42,
    )
    calstudy.run(out, synth_cfg=config, seeds=range(5), clip_norms=(1.0,))
    return out / "calibration_study.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epsilon", type=int, choices=(1, 3, 8), default=3)
    parser.add_argument("--rerun", action="store_true",
                        help="train all arms on 40 synthetic sites (slow, requires HarmoniFL)")
    args = parser.parse_args()
    path = rerun() if args.rerun else ARCHIVE
    print("Fresh synthetic run" if args.rerun else "Archived synthetic results (no training)")
    print(f"Source: {path.name}, epsilon = {args.epsilon}, all hospitals")
    raw, adjusted, ranking = paired_gaps(path, args.epsilon)
    print(f"Private minus ordinary log loss: {raw:+.3f} before, {adjusted:+.3f} after site offsets")
    if raw > 0:
        print(f"Share closed = 1 - ({adjusted:.3f} / {raw:.3f}) = {1-adjusted/raw:.1%}")
    else:
        print("No positive raw gap. Report the absolute differences.")
    print(f"Paired AUROC change: {ranking:+.3f} (a site offset preserves rank)")


if __name__ == "__main__":
    main()
