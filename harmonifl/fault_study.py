"""Paired synthetic course benchmark with validation recalibration, separate from suite E8."""
import json
import pathlib
from dataclasses import replace
from tempfile import TemporaryDirectory

from . import fl, synth
from .dp import DPConfig
from .experiments import BASE, prepare, _nodes, _recalibrate, _row, _log_release, summary_table
from .ledger import Ledger


def run_e8(workdir: pathlib.Path, synth_cfg: synth.SynthConfig, ledger: Ledger, seeds=range(5)) -> dict:
    """Matched synthetic fault and noise interventions. No external registry is reused."""
    workdir.mkdir(parents=True, exist_ok=True)
    if any(synth_cfg.regions.get(r, 0) < 2 for r in ("Midwest", "South")):
        raise ValueError("E8 needs two Midwest and two South hospitals for fault injection")
    with TemporaryDirectory(dir=workdir) as tmp:
        clean, _, baseline, _ = prepare(pathlib.Path(tmp) / "clean", synth_cfg)
        infos, gates, frames, faulty = prepare(pathlib.Path(tmp) / "faulty", synth_cfg, faults=True)
    passed = {h for h, g in gates.items() if g["passed"]}
    clean_ids = passed - set(faulty)
    if not clean_ids or len(passed) < 3:
        raise ValueError("E8 needs a clean evaluation hospital and three eligible training hospitals")
    cfg = replace(BASE, secagg="regional", rounds=BASE.rounds // 2, region_rounds=2, select_best=False)
    arms = [("E8 reference", clean, baseline, None, cfg),
            ("E8 faulty", infos, frames, None, cfg),
            ("E8 gated", infos, frames, passed, cfg),
            ("E8 DP only", clean, baseline, None, replace(cfg, dp=DPConfig(3.0)))]
    rows = []
    for seed in seeds:
        for name, hospitals, data, keep, config in arms:
            nodes = _nodes(hospitals, data["first"], keep)
            res = fl.run(nodes, replace(config, seed=seed))
            _recalibrate(nodes, res)
            scoring = [n for n in nodes if n.info.hospital_id in clean_ids]
            rows.append({**_row(name, res, fl.evaluate(scoring, res)), "seed": seed, "lr": config.lr})
            _log_release(ledger, f"{name} seed{seed}", res, nodes, "patient (first ICU stay)")
    return {"faulty_sites": faulty, "gate_failed": sorted(set(gates) - passed),
            "evaluation_sites": sorted(clean_ids), "rows": rows}


def demo_config():
    return synth.SynthConfig(regions={"Midwest": 5, "South": 4, "West": 3, "Northeast": 2},
                             n_unknown_region=1, stays_per_hospital=(150, 500))


def fault_demo(out: pathlib.Path, seeds: int) -> None:
    ledger = Ledger(out / "ledger.jsonl")
    ledger.append("stats_release", what="Synthetic reference totals, standardization and calibration",
                  protection="Simulation only. No end-to-end DP.")
    result = run_e8(out, demo_config(), ledger, seeds=range(seeds))
    (out / "e8.json").write_text(json.dumps(result, indent=2))
    table = "\n".join(summary_table(result["rows"]))
    (out / "e8.md").write_text("# Synthetic fault experiment\n\n" + table + "\n")
    print(table)
