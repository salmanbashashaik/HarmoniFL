"""E13: what does patient-level DP cost each hospital, and can the hospital repair it itself?

Rescaling a hospital's risks (p = sigmoid(a * logit + c), a > 0) keeps its patients in the same order,
so on-site recalibration can repair calibration but can never change that hospital's AUROC. E13
therefore reports the two separately. One set of trained models is scored four ways:

    raw          the released model as it is
    shared       one intercept for the network, fitted with secure aggregation (as in E2-E7; not DP)
    site         each hospital's own intercept, fitted and kept on site
    site+slope   each hospital's own intercept and slope, fitted and kept on site

The "clipping only" arm runs the DP code with the noise off. It has no privacy; it separates the bias
from clipping each patient's gradient from the variance of the noise. With several clip norms (the
clip-norm check in docs/21), both clipped arms run at each norm, named with it.

Training stops at a fixed round and learning rates come from the public proxy network, so validation
patients are used for nothing but recalibration. Protocol and hypotheses: docs/21.
"""
from __future__ import annotations

import json
import pathlib
from collections import defaultdict
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from . import experiments as ex
from . import fl, synth
from .dp import DPConfig
from .ledger import Ledger
from .metrics import calibration, calibration_in_the_large, summarize

LOCAL, NO_DP, CLIP = "local-only", "federated, no DP", "federated, clipping only"
LR_GRID = (0.03, 0.1, *ex.DP_LR_GRID)  # clipped arms
MODES = ("raw", "shared", "site", "site+slope")
SLOPE_SD = 0.5        # prior on a hospital's slope: N(1, 0.5^2); on its intercept: N(0, 1)
MIN_EVENTS = 5        # deaths and survivors a test split needs before its AUROC counts
# A figure resting on fewer hospitals is not reported. Below 4, resampling k hospitals gives one hospital
# k times with probability k^-k >= 2.5%, so an end of a 95% interval would be that hospital's own value.
MIN_HOSPITALS = 4


def fit_site(z: np.ndarray, y: np.ndarray, slope: bool) -> tuple[float, float]:
    """(a, c) for one hospital: penalised logistic fit on its validation patients' logits."""
    def loss(t):
        a, c = (t[1], t[0]) if slope else (1.0, t[0])
        m = a * z + c
        r = 1 / (1 + np.exp(-m)) - y
        value = np.sum(np.logaddexp(0, m) - y * m) + c ** 2 / 2 + (a - 1) ** 2 / (2 * SLOPE_SD ** 2)
        grad = [r.sum() + c, (r * z).sum() + (a - 1) / SLOPE_SD ** 2]
        return value, np.array(grad if slope else grad[:1])
    t = minimize(loss, [0.0, 1.0] if slope else [0.0], jac=True, method="L-BFGS-B",
                 bounds=[(None, None), (0.01, None)] if slope else None).x
    return (float(t[1]) if slope else 1.0), float(t[0])


def log_loss(y: np.ndarray, m: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0, m) - y * m))


def score(nodes: list[fl.Node], res: fl.RunResult) -> dict:
    """{mode: {hospital: (test labels, recalibrated test logits)}} for one trained model."""
    local = res.cfg.mode == "local"
    shared = (1.0, 0.0) if local else fl.federated_recalibrate(nodes, res)
    out = defaultdict(dict)
    for n in nodes:
        w = res.local_weights[n.id] if local else res.weights
        z_val, z_test = (fl._logits(res.cfg.model, w, n.X[s]) for s in ("val", "test"))
        maps = {"raw": (1.0, 0.0), "site": fit_site(z_val, n.y["val"], False),
                "site+slope": fit_site(z_val, n.y["val"], True)}
        if not local:
            maps["shared"] = shared
        for mode, (a, c) in maps.items():
            out[mode][n.id] = (n.y["test"], a * z_test + c)
    return out


def smallest_quarter(nodes: list[fl.Node]) -> list[str]:
    """The hospitals with the fewest training patients: chosen by size, before looking at any result."""
    ranked = sorted(nodes, key=lambda n: (n.n(), n.id))
    return [n.id for n in ranked[:max(1, round(len(ranked) / 4))]]


def hospital_rows(scored: dict, arm: str, seed: int) -> list[dict]:
    rows = []
    for mode, by_node in scored.items():
        for h, (y, m) in by_node.items():
            events = min(y.sum(), len(y) - y.sum())
            ok = events >= MIN_EVENTS
            rows.append({"arm": arm, "mode": mode, "seed": seed, "hospital": h, "log_loss": log_loss(y, m),
                         "auroc": summarize(y, 1 / (1 + np.exp(-m)))["auroc"] if ok else None,
                         "abs_citl": abs(calibration_in_the_large(y, 1 / (1 + np.exp(-m)))) if ok else None})
    return rows


def _mean(values) -> float | None:
    """A hospital average, or None if it would rest on fewer than MIN_HOSPITALS hospitals."""
    values = list(values)
    return float(np.mean(values)) if len(values) >= MIN_HOSPITALS else None


def _boot(diff: np.ndarray, draws: int = 2000) -> list[float] | None:
    """Mean and 95% interval, resampling hospitals (the unit a new network would vary in)."""
    if len(diff) < MIN_HOSPITALS:
        return None
    rng = np.random.default_rng(0)
    means = diff[rng.integers(0, len(diff), (draws, len(diff)))].mean(1)
    return [float(diff.mean()), *(float(q) for q in np.quantile(means, [0.025, 0.975]))]


def analyse(rows: list[dict], pooled: list[dict], small: list[str]) -> dict:
    """Aggregates only: arm-by-mode table, and each DP arm's paired per-hospital cost against no DP."""
    cell = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cell[r["arm"], r["mode"]][r["hospital"]].append(r)

    def per_hospital(arm, mode, key):  # seed average per hospital
        got = {h: [r[key] for r in rs if r[key] is not None] for h, rs in cell[arm, mode].items()}
        return {h: float(np.mean(v)) for h, v in got.items() if v}

    table = []
    for arm, mode in cell:
        auc, ll, citl = (per_hospital(arm, mode, k) for k in ("auroc", "log_loss", "abs_citl"))
        mine = [p for p in pooled if (p["arm"], p["mode"]) == (arm, mode)]
        table.append({"arm": arm, "mode": mode, "auroc": _mean(auc.values()),
                      "auroc_small": _mean(v for h, v in auc.items() if h in small),
                      "log_loss": _mean(ll.values()),
                      "log_loss_small": _mean(ll[h] for h in small),
                      "abs_citl": _mean(citl.values()), "citl": float(np.mean([p["citl"] for p in mine])),
                      "slope": float(np.mean([p["slope"] for p in mine]))})
    costs = []
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    for arm in [a for a in arms if a not in (LOCAL, NO_DP)]:
        for group in ("all", "smallest quarter"):
            keep = lambda d: {h: v for h, v in d.items() if group == "all" or h in small}  # noqa: E731
            entry = {"arm": arm, "group": group}
            for mode in MODES:
                a, b = keep(per_hospital(arm, mode, "log_loss")), per_hospital(NO_DP, mode, "log_loss")
                entry[f"log_loss_cost {mode}"] = _boot(np.array([a[h] - b[h] for h in sorted(a)]))
            a, b = keep(per_hospital(arm, "raw", "auroc")), per_hospital(NO_DP, "raw", "auroc")
            both = sorted(set(a) & set(b))
            entry["auroc_cost"] = _boot(np.array([a[h] - b[h] for h in both])) if both else None
            a, b = keep(per_hospital(arm, "site+slope", "log_loss")), per_hospital(LOCAL, "site+slope", "log_loss")
            entry["vs_local"] = _boot(np.array([a[h] - b[h] for h in sorted(a)]))
            costs.append(entry)
    return {"table": table, "costs": costs, "hospitals": len({r["hospital"] for r in rows}),
            "small_hospitals": len(small), "seeds": len({r["seed"] for r in rows})}


def make_arms(epsilons=(8.0, 3.0, 1.0), clip_norms=(1.0,)) -> dict[str, fl.FLConfig]:
    """E13's arms. With clip norms other than the default 1.0 alone, each clipped arm's name ends in its norm."""
    fixed = replace(ex.BASE, secagg="regional", rounds=ex.BASE.rounds // 2, region_rounds=2, select_best=False)
    arms = {LOCAL: replace(ex.BASE, mode="local", select_best=False), NO_DP: fixed}
    for c in clip_norms:
        tag = "" if tuple(clip_norms) == (1.0,) else f", C={c:g}"
        arms[CLIP + tag] = replace(fixed, dp=DPConfig(noise_multiplier=0.0, max_grad_norm=c))
        arms.update({f"federated, eps={e:g}{tag}": replace(fixed, dp=DPConfig(e, max_grad_norm=c)) for e in epsilons})
    return arms


def run(workdir: str | pathlib.Path, synth_cfg: synth.SynthConfig | None = None, seeds=(0,),
        epsilons=(8.0, 3.0, 1.0), clip_norms=(1.0,)) -> dict:
    """Reuses WORKDIR/network if it exists (e.g. built from eICU on your own machine)."""
    workdir = pathlib.Path(workdir)
    ledger = Ledger(workdir / "calibration_ledger.jsonl")  # the suite keeps its own
    infos, gates, frames, _ = ex.prepare(workdir / "network", synth_cfg or synth.SynthConfig())
    infos = [i for i in infos if gates[i.hospital_id]["passed"]]
    proxy, _, proxy_frames, _ = ex.prepare(workdir / "proxy_network", synth.SynthConfig(seed=1000), fhir_regions=())
    arms = make_arms(epsilons, clip_norms)
    lrs = {}
    for arm, cfg in arms.items():
        grid = LR_GRID if cfg.dp else ex.LR_GRID
        lrs[arm] = ex._grid_search(proxy, proxy_frames["first"], cfg, 0, grid)[1].cfg.lr
    rows, pooled, small = [], [], None
    for seed in seeds:
        for arm, cfg in arms.items():
            nodes = ex._nodes(infos, frames["first"])
            small = small or smallest_quarter(nodes)
            res = fl.run(nodes, replace(cfg, lr=lrs[arm], seed=seed))
            if arm != LOCAL and not arm.startswith(CLIP):  # never released: one stays on site, one is a control
                ex._log_release(ledger, f"E13 {arm} seed{seed}", res, nodes, "patient (first ICU stay)",
                                tuned_on="public synthetic proxy network (no privacy cost)")
            scored = score(nodes, res)
            rows += hospital_rows(scored, arm, seed)
            for mode, by_node in scored.items():
                y, m = (np.concatenate(v) for v in zip(*by_node.values()))
                pooled.append({"arm": arm, "mode": mode, "slope": calibration(y, 1 / (1 + np.exp(-m)))[1],
                               "citl": calibration_in_the_large(y, 1 / (1 + np.exp(-m)))})
            print(f"  E13 {arm:24s} seed {seed} done", flush=True)
    out = {**analyse(rows, pooled, small), "lr": lrs}
    (workdir / "calibration_hospitals_PRIVATE.json").write_text(json.dumps(rows))
    (workdir / "calibration_study.json").write_text(json.dumps(out, indent=1))
    (workdir / "calibration_study.md").write_text(report(out))
    return out


def report(out: dict) -> str:
    ci = lambda t: "n/a" if t is None else f"{t[0]:+.3f} ({t[1]:+.3f} to {t[2]:+.3f})"  # noqa: E731
    f = lambda v, spec: "n/a" if v is None else format(v, spec)  # noqa: E731
    lines = ["# E13: the cost of patient-level DP, and what a hospital can repair", "",
             f"{out['hospitals']} hospitals, {out['seeds']} seeds. Hospital averages; \"small\" is the "
             f"{out['small_hospitals']} hospitals with the fewest training patients. A hospital average resting "
             f"on fewer than {MIN_HOSPITALS} hospitals is n/a.", "",
             "| Model | Recalibration | AUROC | AUROC, small | Log loss | Log loss, small | abs. cal. in the large | "
             "Pooled cal. in the large | Pooled slope |", "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['arm']} | {r['mode']} | {f(r['auroc'], '.3f')} | {f(r['auroc_small'], '.3f')} | "
              f"{f(r['log_loss'], '.3f')} | {f(r['log_loss_small'], '.3f')} | {f(r['abs_citl'], '.2f')} | "
              f"{r['citl']:+.2f} | {r['slope']:.2f} |" for r in out["table"]]
    lines += ["", "## Paired cost of DP per hospital (DP minus no DP, same recalibration; 95% interval over hospitals)",
              "", "Log loss: positive is worse. AUROC: negative is worse; no on-site recalibration can change it. "
              "\"vs local\" is log loss against the hospital's own model, both with site+slope: negative means "
              "joining still pays.", "",
              "| Model | Hospitals | Log loss, raw | Log loss, shared | Log loss, site | Log loss, site+slope | "
              "AUROC | vs local |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {c['arm']} | {c['group']} | " + " | ".join(ci(c[f'log_loss_cost {m}']) for m in MODES)
              + f" | {ci(c['auroc_cost'])} | {ci(c['vs_local'])} |" for c in out["costs"]]
    return "\n".join(lines) + "\n"
