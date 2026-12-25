<!-- Synthetic data only, no credentialed data. Seeds 0-4 on `dev`, December 2026, after the fix to intercept recalibration (see below). Made by calling `experiments.run_e8` and `experiments.run_e12` directly, as in "Reproduce". -->

# E8 and E12 over 5 seeds

A seed changes the training randomness (SGD order, DP noise, the synthesizers' sampling), not the patient splits, which are fixed per hospital. So ± is the SD over 5 training runs on the same splits, not test-set sampling error. Seeds 0 and 1 reproduce the earlier 2-seed tables exactly.

## E8: harmonisation faults vs the DQ gate (evaluated on clean hospitals only)

The 15-hospital network of `harmonifl demo`, the same one as [demo_results_v0.9.md](demo_results_v0.9.md). Injected: {1: 'temp_fahrenheit', 6: 'creat_unit_mislabel', 2: 'local_lab_names', 7: 'label_drift'}. Gate excluded: [1, 2, 6, 7]. No recalibration, so calibration damage stays visible.

| Experiment | seeds | AUROC | worst-hospital AUROC | cal. slope | cal. in the large | Brier | eps (max) | lr chosen |
|---|---|---|---|---|---|---|---|---|
| E8 reference: no faults | 5 | 0.779 ± 0.004 | 0.606 ± 0.004 | 1.27 ± 0.05 | -0.94 ± 0.02 | 0.080 ± 0.001 |  | 0.1 |
| E8 faulty sites, no DQ gate | 5 | 0.787 ± 0.004 | 0.630 ± 0.013 | 1.26 ± 0.04 | -1.01 ± 0.02 | 0.081 ± 0.001 |  | 0.1 |
| E8 faulty sites, DQ gate on | 5 | 0.771 ± 0.006 | 0.590 ± 0.007 | 1.34 ± 0.03 | -0.90 ± 0.02 | 0.079 ± 0.000 |  | 0.1 |

E8 can't run on the 6-hospital `--small` network. Its four faults take both Midwest and both South hospitals, and the two West hospitals left after the gate are fewer than secure aggregation's minimum of 3 (`run_e8` stops with "thinner than min_k=3").

## E12: DP synthetic data, two synthesizers

The 6-hospital `harmonifl build-synthetic --small` network (seed 0), as in [docs/19](../19-synthetic-vs-federated.md#tree-vs-class-conditional-synthesizer-small-synthetic-network-5-seeds).

| Experiment | seeds | AUROC | worst-hospital AUROC | cal. slope | cal. in the large | Brier | eps (max) | lr chosen |
|---|---|---|---|---|---|---|---|---|
| E12 reference: pooled real data, same trainer, no privacy | 5 | 0.786 ± 0.000 | 0.840 ± 0.000 | 0.56 ± 0.00 | -0.13 ± 0.00 | 0.072 ± 0.000 |  |  |
| E12 reference: pooled real data binned like E12, no privacy | 5 | 0.759 ± 0.000 | 0.790 ± 0.000 | 0.48 ± 0.00 | -0.08 ± 0.00 | 0.074 ± 0.000 |  |  |
| E12 reference: same generator, no noise, no privacy | 5 | 0.866 ± 0.017 | 0.849 ± 0.016 | 0.15 ± 0.02 | -1.33 ± 0.63 | 0.099 ± 0.007 |  |  |
| E12 reference: tree generator, no noise, no privacy | 5 | 0.853 ± 0.016 | 0.830 ± 0.027 | 0.28 ± 0.01 | -0.81 ± 0.20 | 0.091 ± 0.003 |  |  |
| E12 DP synthetic data, pooled eps=1 | 5 | 0.628 ± 0.102 | 0.637 ± 0.116 | 0.16 ± 0.14 | -0.45 ± 0.27 | 0.104 ± 0.015 | 1.00 |  |
| E12 tree DP synthetic data, pooled eps=1 | 5 | 0.650 ± 0.201 | 0.618 ± 0.207 | 0.15 ± 0.26 | -0.29 ± 0.21 | 0.095 ± 0.012 | 1.00 |  |
| E12 DP synthetic data, pooled eps=3 | 5 | 0.779 ± 0.051 | 0.728 ± 0.073 | 0.21 ± 0.06 | -0.75 ± 0.48 | 0.104 ± 0.016 | 3.00 |  |
| E12 tree DP synthetic data, pooled eps=3 | 5 | 0.738 ± 0.105 | 0.680 ± 0.149 | 0.33 ± 0.17 | -0.28 ± 0.27 | 0.086 ± 0.009 | 3.00 |  |
| E12 DP synthetic data, pooled eps=8 | 5 | 0.844 ± 0.023 | 0.823 ± 0.022 | 0.17 ± 0.02 | -1.18 ± 0.50 | 0.103 ± 0.006 | 8.00 |  |
| E12 tree DP synthetic data, pooled eps=8 | 5 | 0.830 ± 0.019 | 0.809 ± 0.032 | 0.31 ± 0.06 | -0.82 ± 0.38 | 0.096 ± 0.009 | 8.00 |  |

Before the fix to intercept recalibration (`fl.federated_recalibrate`), seed 3 at ε = 1 scored AUROC 0.500 with both synthesizers. Their models' risks were far too low (the exact intercept corrections are +3.49 and +4.67). Newton's method overshot, then diverged to an intercept of −2 × 10⁸, so every prediction became 0. Those runs now score 0.605 and 0.787. No other row changed.

## Reproduce

About 2 minutes on 2 CPU cores. `harmonifl demo --seeds 5` makes the same E8 calls, along with every other arm.

```python
import pathlib

from harmonifl import experiments as ex, synth
from harmonifl.ledger import Ledger

demo = synth.SynthConfig(regions={"Midwest": 5, "South": 4, "West": 3, "Northeast": 2}, n_unknown_region=1,
                         stays_per_hospital=(150, 500))   # harmonifl demo
small = synth.SynthConfig(regions={"Midwest": 2, "South": 2, "West": 2}, n_unknown_region=0,
                          stays_per_hospital=(200, 350))  # harmonifl build-synthetic --small
for name, cfg in (("e8", demo), ("e12", small)):
    out = pathlib.Path("runs") / name
    infos, gates, frames, _ = ex.prepare(out / "network", cfg)
    infos = [i for i in infos if gates[i.hospital_id]["passed"]]
    ledger = Ledger(out / "ledger.jsonl")
    if name == "e8":
        rows = ex.run_e8(out, cfg, ledger, clean=(infos, frames["first"]), seeds=range(5))["rows"]
    else:
        rows = ex.run_e12(infos, frames["first"], ledger, seeds=range(5))
    print("\n".join(ex.summary_table(rows)))
```
