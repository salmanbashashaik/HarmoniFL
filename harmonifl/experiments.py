"""Experiment suite E1-E9 on a simulated network, with ledger logging and a generated report.

    E1 local-only        E2 centralized        E3 flat FedAvg
    E4 hierarchical (2 regional rounds per national round; same local compute as E3)
    E5 E4 + per-tier SecAgg (utility must equal E4)
    E6 E5 + DP on ALL stays (record-level unit of privacy)
    E7 E5 + patient-level DP at several epsilons
    E8 faulty sites (unit errors, unmapped codes, label drift) with and without the DQ gate
    E9 thin-region policy: merge vs keep, under SecAgg + DP
"""
from __future__ import annotations

import json
import pathlib
import statistics
import time
import warnings
from dataclasses import asdict, replace

import duckdb
import numpy as np

from . import analytics, cohort, dpsynth, dq, fl, secagg, synth
from . import policy as policymod
from .audit import inversion, lira, onerun
from .dp import DPConfig
from .ledger import Ledger
from .network import build_network, load_registry
from .vocab import Vocabulary

warnings.filterwarnings("ignore", message=".*Secure RNG turned off.*")
warnings.filterwarnings("ignore", message=".*Using a non-full backward hook.*")
warnings.filterwarnings("ignore", message=".*Full backward hook is firing.*")  # Opacus + torch, harmless here
warnings.filterwarnings("ignore", message="Mean of empty slice")

BASE = fl.FLConfig(mode="hier", rounds=20, lr=0.1, batch_size=32)
DP_LR = 0.5
LR_GRID = (0.1, 0.3, 1.0)        # every arm picks its learning rate on federated validation loss
PERSONALISE = {"E5 hier+SecAgg": "E10 E5 + site intercepts",
               "E7 patient-level DP eps=3": "E11 E7 eps=3 + site intercepts"}
DP_LR_GRID = (0.25, 0.5, 1.0)    # DP-SGD wants larger steps; each DP tuning run spends privacy budget
FAULT_PLAN = {"temp_fahrenheit": "Midwest", "creat_unit_mislabel": "South",
              "local_lab_names": "Midwest", "label_drift": "South"}


def prepare(workdir: pathlib.Path, synth_cfg: synth.SynthConfig, faults: bool = False,
            fhir_regions: tuple[str, ...] = ("West",)):
    """Build (or reuse) a network; return node infos, DQ gate results and cohort frames per spec."""
    vocab = Vocabulary()
    faulty_ids = {}
    if (workdir / "registry.json").exists() and not faults:  # e.g. a network built from real eICU files
        tables = None
    else:
        tables = synth.generate(synth_cfg)
    if faults:
        hospitals = tables["hospital"]
        used = set()
        for fault, region in FAULT_PLAN.items():
            hid = int(hospitals[(hospitals.region == region) & ~hospitals.hospitalid.isin(used)].hospitalid.iloc[0])
            used.add(hid)
            faulty_ids[hid] = fault
            tables = synth.inject_fault(tables, hid, fault)
    infos = load_registry(workdir) if (workdir / "registry.json").exists() else build_network(
        tables, workdir, fhir_regions=fhir_regions, vocab=vocab)
    contributions = {}
    for i in infos:
        con = duckdb.connect(i.db_path, read_only=True)
        contributions[str(i.hospital_id)] = dq.reference_contribution(con)
        con.close()
    reference = dq.network_reference(contributions, {str(i.hospital_id): str(i.region) for i in infos},
                                     min_k=BASE.min_k)
    gates, frames = {}, {"first": {}, "all": {}}
    for i in infos:
        con = duckdb.connect(i.db_path, read_only=True)
        gates[i.hospital_id] = dq.gate(dq.local_checks(con, vocab) + dq.reference_checks(con, reference))
        frames["first"][i.hospital_id] = cohort.build(con, vocab, cohort.CohortSpec(first_stay_only=True))
        frames["all"][i.hospital_id] = cohort.build(con, vocab, cohort.CohortSpec(first_stay_only=False))
        con.close()
    return infos, gates, frames, faulty_ids


def _load_policies(directory: pathlib.Path, infos, ledger: Ledger) -> dict | None:
    """Per-hospital policy files (`harmonifl policy init`), if the network has them; their hashes
    go into the ledger so every later release can be traced to the rules in force."""
    if not directory.exists():
        return None
    policies = policymod.load_policies(directory, [i.hospital_id for i in infos])
    for h, p in sorted(policies.items()):
        ledger.append("policy", hospital=h, policy_hash=p.digest, policy=p.to_dict())
    return policies


def _policy_filter(infos, cfg: fl.FLConfig, policies: dict):
    """Drop hospitals whose policy refuses this training run; tighten min_k to the strictest policy.

    Local-only (E1) and centralised (E2) arms are simulation baselines: nothing leaves a hospital in
    E1, and E2 would need raw rows to leave, which no real policy would allow, so neither is checked.
    """
    if cfg.mode in ("local", "central"):
        return infos, cfg, []
    settings = policymod.network_settings([policies[str(i.hospital_id)] for i in infos])
    cfg = replace(cfg, min_k=max(cfg.min_k, settings["min_k"]))
    eps = cfg.dp.epsilon if cfg.dp is not None else None
    kept, refusals = [str(i.hospital_id) for i in infos], []
    while True:  # removing a hospital can shrink a group below someone else's minimum
        if cfg.mode == "flat":
            groups = {"national": kept}
        else:
            groups: dict[str, list[str]] = {}
            region = {str(i.hospital_id): str(i.region) for i in infos}
            for h in kept:
                groups.setdefault(region[h], []).append(h)
            if cfg.thin_policy == "merge":
                groups = secagg.merge_thin_groups(groups, cfg.min_k)
        group_of = {h: len(m) for m in groups.values() for h in m}
        now_kept, new_refusals = policymod.eligible(policies, kept, eps, group_of)
        refusals += new_refusals
        if len(now_kept) == len(kept):
            break
        kept = now_kept
    return [i for i in infos if str(i.hospital_id) in kept], cfg, refusals


def _nodes(infos, frames, keep=None):
    return [fl.Node(i, frames[i.hospital_id]) for i in infos if keep is None or i.hospital_id in keep]


def _val_loss(nodes: list[fl.Node], res: fl.RunResult) -> float:
    num = den = 0.0
    for n in nodes:
        w = res.local_weights[n.id] if res.cfg.mode == "local" else res.weights
        num += fl.bce(n.y["val"], fl.predict(res.cfg.model, w, n.X["val"])) * n.n("val")
        den += n.n("val")
    return num / den


def _grid_search(infos, frames, cfg: fl.FLConfig, seed: int, grid) -> tuple[float, fl.RunResult, list]:
    best = None
    for lr in grid:
        nodes = _nodes(infos, frames)
        res = fl.run(nodes, replace(cfg, lr=lr, seed=seed))
        loss = _val_loss(nodes, res)
        if best is None or loss < best[0]:
            best = (loss, res, nodes)
    return best


def _tuned(infos, frames, cfg: fl.FLConfig, seed: int, tune: bool, proxy=None):
    """Pick the learning rate with the lowest federated validation loss, by the same rule for every arm.

    Non-private arms search on the real validation data. DP arms search on a public synthetic
    proxy network instead, then train once on the real hospitals, so the reported epsilon covers
    the only private run. Returns (result, nodes, private training runs, where tuning happened).
    """
    if not tune:
        _, res, nodes = _grid_search(infos, frames, cfg, seed, (cfg.lr,))
        return res, nodes, 1, "fixed"
    if cfg.dp is None or proxy is None:
        _, res, nodes = _grid_search(infos, frames, cfg, seed, LR_GRID if cfg.dp is None else DP_LR_GRID)
        return res, nodes, len(LR_GRID if cfg.dp is None else DP_LR_GRID), "validation data"
    _, proxy_res, _ = _grid_search(proxy[0], proxy[1], cfg, seed, DP_LR_GRID)
    _, res, nodes = _grid_search(infos, frames, cfg, seed, (proxy_res.cfg.lr,))
    return res, nodes, 1, "public synthetic proxy network (no privacy cost)"


def _recalibrate(nodes: list[fl.Node], res: fl.RunResult) -> None:
    """Same rule for every arm: federated intercept recalibration on validation data, folded into the model."""
    if res.cfg.mode == "local":
        for n in nodes:
            a, c = fl.federated_recalibrate([n], res)
            res.local_weights[n.id] = fl.fold_recalibration(res.cfg.model, res.local_weights[n.id], a, c)
        return
    a, c = fl.federated_recalibrate(nodes, res)
    res.weights = fl.fold_recalibration(res.cfg.model, res.weights, a, c)
    res.recalibration = {"slope": a, "intercept": c}


def _log_release(ledger: Ledger, artifact: str, res: fl.RunResult, nodes: list[fl.Node], unit: str,
                 tuning_runs: int = 1, tuned_on: str = "fixed") -> None:
    cfg = res.cfg
    entry = {"artifact_id": artifact, "mode": cfg.mode, "aggregation": f"secagg={cfg.secagg}",
             "groups": res.groups, "thin_groups": res.thin_groups, "tuning_runs": tuning_runs, "lr": cfg.lr,
             "tuned_on": tuned_on,
             "recalibration": getattr(res, "recalibration", None)}
    if cfg.dp is not None:
        sig = [n.sigma for n in nodes]
        entry.update(epsilon_max=max(res.epsilons.values()), epsilon_per_hospital=res.epsilons,
                     delta=cfg.dp.delta, unit_of_privacy=unit, accountant="RDP (Opacus)",
                     sigma_min=min(sig), sigma_max=max(sig), max_grad_norm=cfg.dp.max_grad_norm,
                     steps_max=max(n.steps for n in nodes))
    else:
        entry.update(epsilon_max=None)
    ledger.append("model_release", **entry)


def _row(name: str, res: fl.RunResult, ev: dict) -> dict:
    p = ev["pooled"]
    return {"experiment": name, "auroc": p.get("auroc"), "auprc": p.get("auprc"), "brier": p.get("brier"),
            "cal_slope": p.get("cal_slope"), "cal_in_the_large": p.get("cal_in_the_large"), "ece": p.get("ece"),
            "worst_hospital_auroc": ev["worst_hospital_auroc"], "n_test": p.get("n"),
            "epsilon_max": max(res.epsilons.values()) if res.epsilons else None,
            "best_round": res.best_round, "bytes_up": sum(res.bytes_up.values()) if res.bytes_up else 0,
            "thin_groups": res.thin_groups, "seconds": round(res.seconds, 1), "reliability": ev["reliability"]}


def run_suite(workdir: str | pathlib.Path, synth_cfg: synth.SynthConfig | None = None, seeds=(0,),
              epsilons=(1.0, 3.0, 8.0), audits: bool = True, faults: bool = True, gate: bool = True,
              tune: bool = True, synthetic: bool = True) -> dict:
    workdir = pathlib.Path(workdir)
    registry = workdir / "network" / "registry.json"
    if registry.exists() and (audits or faults):
        marker = registry.with_name("SOURCE")
        if not marker.exists() or marker.read_text().strip() != "synthetic":
            raise ValueError("Use --no-audits --no-faults for external networks")
    synth_cfg = synth_cfg or synth.SynthConfig()
    ledger = Ledger(workdir / "ledger.jsonl")
    all_infos, gates, frames, _ = prepare(workdir / "network", synth_cfg)
    # Public stand-in for hyperparameter search on DP arms: same generator, different seed, never real data.
    proxy_infos, _, proxy_frames, _ = prepare(workdir / "proxy_network", replace(synth_cfg, seed=synth_cfg.seed + 1000),
                                              fhir_regions=())
    policies = _load_policies(workdir / "network" / "policies", all_infos, ledger)
    refusals: list[dict] = []
    if policies:  # a hospital that won't share even its quality summary can't join
        for i in all_infos:
            try:
                policies[str(i.hospital_id)].check_output("dq_summary")
            except policymod.PolicyRefusal as r:
                refusals.append({**r.to_dict(), "request": "join study"})
                ledger.append("refusal", **r.to_dict(), request="join study")
        all_infos = [i for i in all_infos if str(i.hospital_id) not in {r["hospital"] for r in refusals}]
    infos = [i for i in all_infos if gates[i.hospital_id]["passed"]] if gate else all_infos
    if not infos:
        raise RuntimeError("every hospital failed the DQ gate; inspect results with --no-gate")
    first = frames["first"]
    source_file = workdir / "network" / "SOURCE"
    out = {"source": source_file.read_text() if source_file.exists() else "unknown",
           "network": [asdict(i) for i in all_infos], "dq": gates, "rows": [],
           "gate_excluded": sorted(i.hospital_id for i in all_infos if i not in infos),
           "policies": {h: p.digest for h, p in policies.items()} if policies else None,
           "policy_refusals": refusals}

    out["feasibility"] = analytics.feasibility(
        {f"h{i.hospital_id:03d}": i.db_path for i in infos}, cohort.CohortSpec(), epsilon=0.1, ledger=ledger,
        policies={f"h{i.hospital_id:03d}": policies[str(i.hospital_id)] for i in infos} if policies else None)
    ledger.append("stats_release", what="feature means/stds for normalisation (sums per region)",
                  protection="secure aggregation at the regional tier; NOT differentially private")
    ledger.append("stats_release", what="intercept recalibration fitted on validation patients (sums per Newton step)",
                  protection="secure aggregation at the regional tier; NOT differentially private")

    plain = replace(BASE, secagg="regional")
    arms = [("E1 local-only", replace(BASE, mode="local"), "first"),
            ("E2 centralized", replace(BASE, mode="central"), "first"),
            ("E3 flat FedAvg", replace(BASE, mode="flat"), "first"),
            ("E4 hierarchical", replace(BASE, rounds=BASE.rounds // 2, region_rounds=2), "first"),
            ("E5 hier+SecAgg", replace(plain, rounds=BASE.rounds // 2, region_rounds=2), "first"),
            ("E6 record-level DP eps=3 (all stays)",
             replace(plain, rounds=BASE.rounds // 2, region_rounds=2, lr=DP_LR, dp=DPConfig(3.0)), "all")]
    arms += [(f"E7 patient-level DP eps={e:g}",
              replace(plain, rounds=BASE.rounds // 2, region_rounds=2, lr=DP_LR, dp=DPConfig(e)), "first")
             for e in epsilons]
    arms += [(f"E9 thin regions {pol} (min_k=4)",
              replace(plain, rounds=BASE.rounds // 2, region_rounds=2, lr=DP_LR, dp=DPConfig(3.0),
                      min_k=4, thin_policy=pol), "first") for pol in ("merge", "keep")]
    for seed in seeds:
        for name, cfg, which in arms:
            arm_infos, cfg = infos, cfg
            if policies:
                arm_infos, cfg, arm_refusals = _policy_filter(infos, cfg, policies)
                for r in arm_refusals:
                    if seed == seeds[0]:
                        out["policy_refusals"].append({**r, "request": name})
                        ledger.append("refusal", **r, request=name)
                if not arm_infos:
                    print(f"  {name:42s} skipped: every hospital's policy refused it", flush=True)
                    continue
            res, nodes, k, tuned_on = _tuned(arm_infos, frames[which], cfg, seed, tune,
                                             proxy=(proxy_infos, proxy_frames[which]))
            _recalibrate(nodes, res)
            ev = fl.evaluate(nodes, res)
            unit = "patient (first ICU stay)" if which == "first" else "record (ICU stay); weaker per patient"
            _log_release(ledger, f"{name} seed{seed}", res, nodes, unit, tuning_runs=k, tuned_on=tuned_on)
            out["rows"].append({**_row(name, res, ev), "seed": seed, "lr": res.cfg.lr})
            if name in PERSONALISE:  # same trained model, plus each hospital's own intercept (kept on site)
                res.personal = fl.local_intercepts(nodes, res)
                out["rows"].append({**_row(PERSONALISE[name], res, fl.evaluate(nodes, res)), "seed": seed,
                                    "lr": res.cfg.lr})
                res.personal = {}
            if seed == seeds[0] and name in ("E5 hier+SecAgg", "E7 patient-level DP eps=3"):
                (workdir / "models").mkdir(exist_ok=True)
                fl.save_model(workdir / "models" / ("E7_eps3.npz" if cfg.dp else "E5_no_dp.npz"), res, {
                    "artifact_id": f"{name} seed{seed}", "hospitals": len(nodes),
                    "epsilon_max": max(res.epsilons.values()) if res.epsilons else None,
                    "delta": cfg.dp.delta if cfg.dp else None, "unit_of_privacy": unit,
                    "pooled_auroc_synthetic_or_local": ev["pooled"].get("auroc")})
            print(f"  {name:42s} seed {seed}: AUROC {ev['pooled'].get('auroc', float('nan')):.3f}", flush=True)

    if synthetic:
        out["rows"] += run_e12(infos, first, ledger, epsilons, seeds)
    if faults:
        out["e8"] = run_e8(workdir, synth_cfg, ledger, clean=(infos, first), seeds=seeds)
    if audits:
        out["audits"] = run_audits(infos, first, ledger)
    (workdir / "results.json").write_text(json.dumps(out, indent=1, default=str))
    (workdir / "privacy_statement.md").write_text(ledger.privacy_statement())
    (workdir / "results.md").write_text(report(out))
    from .figures import make_figures
    make_figures(out, workdir / "figures")
    return out


def run_e12(infos, frames, ledger: Ledger, epsilons=(1.0, 3.0, 8.0), seeds=(0,), delta: float = 1e-5) -> list[dict]:
    """E12: share DP synthetic data instead of training together (see `dpsynth`).

    Each hospital releases one (epsilon, delta)-DP synthetic copy of its training patients; one
    logistic regression is trained on the pooled synthetic rows; then the same intercept
    recalibration and the same evaluation on the hospitals' real test splits as every other arm.
    Feature scaling uses the same secure-aggregated statistics as the federated arms.

    E12 uses a different trainer from E2-E7 (a converged L2 logistic regression instead of a fixed
    number of SGD rounds), so each seed also runs a reference arm with the same trainer on the
    pooled *real* training rows and no privacy. E12 vs its reference isolates the cost of DP
    synthesis; E12 vs E7 mixes the data route with the trainer and must be read with that caveat.

    Two synthesizers run at every epsilon with the same noise: class-conditional one-way marginals
    (`dpsynth.release`) and pairwise marginals on a fixed public tree (`dpsynth.release_tree`).
    """
    tree = dpsynth.public_tree(cohort.FEATURES)
    generators = (
        ("E12 DP synthetic data", "e12", "analytic Gaussian on class-conditional one-way marginals", dpsynth.release),
        ("E12 tree DP synthetic data", "e12-tree", "analytic Gaussian on pairwise marginals of a fixed public tree",
         lambda X, y, eps, d, rng: dpsynth.release_tree(X, y, tree, eps, d, rng)))
    rows = []
    for seed in seeds:
        t0 = time.time()
        nodes = _nodes(infos, frames)
        norm = fl.federated_normalization(nodes, {"all": nodes}, use_secagg=True)
        X_real = np.vstack([n.X["train"].numpy() for n in nodes])
        y_real = np.concatenate([n.y["train"] for n in nodes])
        no_noise = {tag: [gen(n.X["train"].numpy(), n.y["train"], None, delta,
                              np.random.default_rng(fl._seed(f"{tag}-ref", seed, n.id))) for n in nodes]
                    for _, tag, _, gen in generators}
        refs = (("E12 reference: pooled real data, same trainer, no privacy", X_real, y_real),
                ("E12 reference: pooled real data binned like E12, no privacy", dpsynth.binned(X_real), y_real),
                ("E12 reference: same generator, no noise, no privacy",
                 np.vstack([r.X for r in no_noise["e12"]]), np.concatenate([r.y for r in no_noise["e12"]])),
                ("E12 reference: tree generator, no noise, no privacy",
                 np.vstack([r.X for r in no_noise["e12-tree"]]),
                 np.concatenate([r.y for r in no_noise["e12-tree"]])))
        for name, X_fit, y_fit in refs:
            res = fl.RunResult(replace(BASE, mode="central", seed=seed), dpsynth.fit_logreg(X_fit, y_fit), 0,
                               norm=norm)
            _recalibrate(nodes, res)
            res.seconds = time.time() - t0
            rows.append({**_row(name, res, fl.evaluate(nodes, res)), "seed": seed, "lr": None})
            ledger.append("model_release", artifact_id=f"{name} seed{seed}",
                          mode="pooled real rows (simulation only)",
                          aggregation="raw rows would have to leave every hospital", epsilon_max=None)
            print(f"  {name[:42]:42s} seed {seed}: AUROC {rows[-1]['auroc']:.3f}", flush=True)
        for eps in epsilons:
            nodes = _nodes(infos, frames)
            norm = fl.federated_normalization(nodes, {"all": nodes}, use_secagg=True)
            for label, tag, mechanism, gen in generators:
                t0 = time.time()
                releases = []
                for n in nodes:
                    rel = gen(n.X["train"].numpy(), n.y["train"], eps, delta,
                              np.random.default_rng(fl._seed(tag, seed, eps, n.id)))
                    releases.append(rel)
                    ledger.append("synthetic_release", hospital=n.id, epsilon=eps, delta=delta, mechanism=mechanism,
                                  unit_of_privacy="patient (first ICU stay)", sensitivity_l2=rel.sensitivity,
                                  noise_multiplier=rel.noise_multiplier, synthetic_rows=int(len(rel.y)),
                                  upload_bytes=rel.upload_bytes)
                cfg = replace(BASE, mode="central", seed=seed)
                res = fl.RunResult(cfg, dpsynth.fit_pooled(releases), 0, epsilons={n.id: eps for n in nodes},
                                   bytes_up={n.id: r.upload_bytes for n, r in zip(nodes, releases)}, norm=norm)
                _recalibrate(nodes, res)
                res.seconds = time.time() - t0
                name = f"{label}, pooled eps={eps:g}"
                rows.append({**_row(name, res, fl.evaluate(nodes, res)), "seed": seed, "lr": None})
                ledger.append("model_release", artifact_id=f"{name} seed{seed}", mode="pooled DP synthetic data",
                              aggregation="synthetic rows uploaded once per hospital", mechanism="dp_synthetic",
                              epsilon_max=eps, delta=delta, unit_of_privacy="patient (first ICU stay)",
                              accountant="analytic Gaussian mechanism (Balle & Wang 2018), single release",
                              noise_multiplier=releases[0].noise_multiplier, sensitivity_l2=releases[0].sensitivity,
                              recalibration=getattr(res, "recalibration", None))
                print(f"  {name:42s} seed {seed}: AUROC {rows[-1]['auroc']:.3f}", flush=True)
    return rows


def run_e8(workdir: pathlib.Path, synth_cfg: synth.SynthConfig, ledger: Ledger, clean=None,
           seeds=(0,)) -> dict:
    """Same hospitals, but four sites have realistic data faults. Every arm is evaluated on the
    test sets of the same clean hospitals, so the arms are directly comparable. Runs once per
    seed; no recalibration, so calibration damage from label drift stays visible."""
    infos, gates, frames, faulty = prepare(workdir / "network_faulty", synth_cfg, faults=True)
    clean_ids = [i.hospital_id for i in infos if i.hospital_id not in faulty]
    passed = [h for h, g in gates.items() if g["passed"]]
    cfg = replace(BASE, secagg="regional", rounds=BASE.rounds // 2, region_rounds=2)
    rows = []
    arms = [("E8 faulty sites, no DQ gate", infos, frames["first"], None),
            ("E8 faulty sites, DQ gate on", infos, frames["first"], set(passed))]
    if clean is not None:
        arms.insert(0, ("E8 reference: no faults", clean[0], clean[1], None))
    for seed in seeds:
        for name, arm_infos, arm_frames, keep in arms:
            nodes = _nodes(arm_infos, arm_frames, keep)
            res = fl.run(nodes, replace(cfg, seed=seed))
            eval_nodes = [n for n in nodes if n.info.hospital_id in clean_ids]
            rows.append({**_row(name, res, fl.evaluate(eval_nodes, res)), "seed": seed, "lr": res.cfg.lr})
            _log_release(ledger, f"{name} seed{seed}", res, nodes, "none")
    return {"faulty_sites": faulty, "gate_failed": sorted(set(gates) - set(passed)), "rows": rows}


def run_audits(infos, frames, ledger: Ledger) -> dict:
    """Acceptance tests. The one-run audit targets local DP-SGD, where the guarantee lives."""
    out = {}
    audit_cfg = fl.FLConfig(mode="local", model="mlp", rounds=60, lr=1.0, select_best=False)
    no_noise = onerun.run(_nodes(infos, frames), replace(audit_cfg, dp=DPConfig(noise_multiplier=0.0)))
    with_dp = onerun.run(_nodes(infos, frames), replace(audit_cfg, dp=DPConfig(epsilon=1.0)))
    out["one_run_no_noise"] = {**no_noise, "auditor_has_power": no_noise["eps_lower_bound"] > 0.5}
    out["one_run_dp_eps1"] = with_dp
    for test, result in (("one_run_no_noise", out["one_run_no_noise"]), ("one_run_dp_eps1", with_dp)):
        ledger.append("audit", artifact_id="local-dp-sgd-mechanism", test=test, result=result)

    region = sorted({i.region for i in infos})[0]
    sub = [i for i in infos if i.region == region]
    nodes = _nodes(sub, frames)
    cfg = replace(BASE, rounds=5, secagg="regional")
    res = fl.run(nodes, cfg)
    out["gradient_inversion"] = inversion.probe(nodes, cfg, nodes, res.weights)
    ledger.append("audit", artifact_id="aggregation-views", test="gradient_inversion", result=out["gradient_inversion"])

    lira_cfg = replace(BASE, model="mlp", rounds=10, local_epochs=3, lr=0.5, secagg="regional")
    out["lira_no_dp"] = lira.run(_nodes(sub, frames), lira_cfg, n_models=8)
    out["lira_dp_eps3"] = lira.run(_nodes(sub, frames), replace(lira_cfg, dp=DPConfig(3.0)), n_models=8)
    for test in ("lira_no_dp", "lira_dp_eps3"):
        ledger.append("audit", artifact_id=f"{region}-mlp", test=test, result=out[test])
    return out


def _fmt(v, nd=3):
    return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def aggregate(rows: list[dict]) -> list[dict]:
    """Mean and sample SD over seeds for each arm, in the order the arms ran."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["experiment"], []).append(r)

    def ms(rs, key):
        v = [r[key] for r in rs if r.get(key) is not None]
        if not v:
            return None, None
        return float(sum(v) / len(v)), (float(statistics.stdev(v)) if len(v) > 1 else None)
    return [{"experiment": name, "seeds": len(rs), "auroc": ms(rs, "auroc"), "auprc": ms(rs, "auprc"),
             "worst": ms(rs, "worst_hospital_auroc"),
             "cal_slope": ms(rs, "cal_slope"), "citl": ms(rs, "cal_in_the_large"), "brier": ms(rs, "brier"),
             "ece": ms(rs, "ece"), "epsilon_max": ms(rs, "epsilon_max")[0],
             "lrs": sorted({r["lr"] for r in rs if r.get("lr") is not None})} for name, rs in by.items()]


def _pm(pair, nd=3, sign="") -> str:
    mean, sd = pair
    if mean is None:
        return ""
    return f"{mean:{sign}.{nd}f}" + (f" \u00b1 {sd:.{nd}f}" if sd is not None else "")


def _without_worst(lines: list[str], worst: bool) -> list[str]:
    """worst=False drops the worst-hospital column: it is one hospital's own value, which may not be shared."""
    head = next(i for i, line in enumerate(lines) if "| worst-hospital AUROC |" in line)
    col = [c.strip() for c in lines[head].split("|")].index("worst-hospital AUROC")
    if worst:
        return lines
    return [line if i < head else "|".join(c for k, c in enumerate(line.split("|")) if k != col)
            for i, line in enumerate(lines)]


def summary_table(rows: list[dict], worst: bool = True) -> list[str]:
    lines = ["| Experiment | seeds | AUROC | AUPRC | worst-hospital AUROC | cal. slope | cal. in the large | Brier | "
             "ECE | eps (max) | lr chosen |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in aggregate(rows):
        lines.append(f"| {a['experiment']} | {a['seeds']} | {_pm(a['auroc'])} | {_pm(a['auprc'])} | {_pm(a['worst'])} | "
                     f"{_pm(a['cal_slope'], 2)} | {_pm(a['citl'], 2)} | {_pm(a['brier'])} | {_pm(a['ece'])} | "
                     f"{_fmt(a['epsilon_max'], 2)} | "
                     f"{', '.join(f'{x:g}' for x in a['lrs'])} |")
    return _without_worst(lines, worst)


FEDERATED = ("E3", "E4", "E5", "E7", "E9", "E10", "E11")  # train across hospitals, on E2's cohort and test patients
PAIRED = (("auroc", 3), ("auprc", 3), ("worst_hospital_auroc", 3), ("cal_slope", 2), ("cal_in_the_large", 2),
          ("brier", 3), ("ece", 3))


def paired_differences(rows: list[dict], reference: str = "E2 centralized") -> list[dict]:
    """Each federated arm minus the centralised one, seed by seed: mean and sample SD of the differences.

    A seed is paired only if both arms were tested on the same patients. Each hospital's split is the
    same in every seed and arm, so that holds unless a hospital's policy left a hospital out of the
    arm, which then has fewer test patients (`n_test`) than the centralised arm."""
    ref = {r["seed"]: r for r in rows if r["experiment"] == reference}
    pairs: dict[str, list[tuple[dict, dict]]] = {}
    for r in rows:
        e2 = ref.get(r["seed"])
        if r["experiment"].split()[0] in FEDERATED and e2 is not None and r.get("n_test") == e2.get("n_test"):
            pairs.setdefault(r["experiment"], []).append((r, e2))
    out = []
    for name, ps in pairs.items():
        diffs = {"experiment": name, "seeds": len(ps)}
        for key, _ in PAIRED:
            d = [a[key] - b[key] for a, b in ps if a.get(key) is not None and b.get(key) is not None]
            diffs[key] = ((float(sum(d) / len(d)), float(statistics.stdev(d)) if len(d) > 1 else None) if d
                          else (None, None))
        out.append(diffs)
    return out


def paired_table(rows: list[dict], worst: bool = True) -> list[str]:
    """`paired_differences` as a report section; empty without a centralised arm and a federated one."""
    diffs = paired_differences(rows)
    if not diffs:
        return []
    lines = ["## Federated minus centralised, paired by seed", "",
             "Each federated arm on E2's cohort (E3\u2013E5, E7, E9\u2013E11) minus E2, seed by seed: mean \u00b1 SD "
             "of the differences. "
             "Every seed tests the same patients, so the SD shows how much training varies, not how much the "
             "test set could. Higher is better for " + ("AUROC, AUPRC and worst-hospital AUROC" if worst
                                                       else "AUROC and AUPRC") + ", lower for Brier and ECE; "
             "a calibration slope of 1 and calibration in the large (the calibration intercept with the slope "
             "fixed at 1) of 0 are ideal. An arm a hospital's policy left a hospital out of is tested on fewer "
             "patients and isn't paired.", "",
             "| Arm minus E2 | seeds | AUROC | AUPRC | worst-hospital AUROC | cal. slope | cal. in the large | "
             "Brier | ECE |",
             "|---|---|---|---|---|---|---|---|---|"]
    for d in diffs:
        lines.append(f"| {d['experiment']} | {d['seeds']} | "
                     + " | ".join(_pm(d[key], nd, sign="+") for key, nd in PAIRED) + " |")
    return _without_worst(lines, worst)


def report(out: dict) -> str:
    lines = ["# HarmoniFL results", "",
             f"Hospitals: {len(out['network'])}; excluded by the DQ gate: {len(out.get('gate_excluded', []))}. "
             "Values are mean \u00b1 SD over seeds; each arm's learning rate was chosen on federated validation loss.",
             "", *summary_table(out["rows"])]
    lines += ["", "Notes: E6 trains and tests on *all* stays (a different cohort), so compare its privacy unit, "
              "not its AUROC, with E5/E7. Non-private arms tune on real validation data; DP arms tune on a public "
              "synthetic proxy network and train once on the real hospitals, so their epsilon covers one private run. "
              "E10/E11 reuse E5/E7's model with each hospital's own intercept, fitted and kept on site. "
              "E12 trains on pooled DP synthetic data (one release per hospital at the same epsilon as E7), "
              "so compare it with E7 at equal epsilon and with E2. "
              "Figures: `figures/privacy_utility.svg`, `figures/arms.svg`, `figures/reliability.svg`."]
    paired = paired_table(out["rows"])
    if paired:
        lines += ["", *paired]
    if "e8" in out:
        e8 = out["e8"]
        lines += ["", "## E8: harmonisation faults vs the DQ gate (evaluated on clean hospitals only)", "",
                  f"Injected: {e8['faulty_sites']}. Gate excluded: {e8['gate_failed']}. No recalibration, so "
                  "calibration damage stays visible.", "", *summary_table(e8["rows"])]
    if "audits" in out:
        a = out["audits"]
        lines += ["", "## Privacy audits", "",
                  f"- One-run audit, noise OFF: eps lower bound {a['one_run_no_noise']['eps_lower_bound']} "
                  f"(auditor has power: {a['one_run_no_noise']['auditor_has_power']}).",
                  f"- One-run audit, DP eps={a['one_run_dp_eps1']['claimed_epsilon']:.2f}: eps lower bound "
                  f"{a['one_run_dp_eps1']['eps_lower_bound']} (violation: {a['one_run_dp_eps1']['violation']}).",
                  f"- LiRA, no DP: AUC {a['lira_no_dp']['auc']:.3f}, TPR@0.1%FPR {a['lira_no_dp']['tpr_at_0.1%_fpr']:.4f}; "
                  f"with DP eps=3: AUC {a['lira_dp_eps3']['auc']:.3f}, TPR@0.1%FPR {a['lira_dp_eps3']['tpr_at_0.1%_fpr']:.4f}.",
                  "- Gradient inversion (cosine to best-matching real record): " + ", ".join(
                      f"{k} {v:.3f}" for k, v in a["gradient_inversion"].items() if isinstance(v, float)) + "."]
    return "\n".join(lines) + "\n"


def main_demo(workdir: str, quick: bool = True, seeds: int = 1) -> None:
    t = time.time()
    cfg = synth.SynthConfig() if not quick else synth.SynthConfig(
        regions={"Midwest": 5, "South": 4, "West": 3, "Northeast": 2}, n_unknown_region=1, stays_per_hospital=(150, 500))
    run_suite(workdir, cfg, seeds=tuple(range(seeds)))
    print(f"done in {time.time() - t:.0f}s -> {workdir}/results.md, privacy_statement.md, ledger.jsonl")
