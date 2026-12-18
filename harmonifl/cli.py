"""Command line: `harmonifl demo`, `harmonifl suite`, `harmonifl harmonize-eicu`, `harmonifl policy`, ..."""
from __future__ import annotations

import argparse
import pathlib

from . import experiments, share, synth
from .network import build_network_from_eicu


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="harmonifl", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="quick end-to-end run on a small synthetic network (minutes on a laptop)")
    d.add_argument("--out", default="runs/demo")
    d.add_argument("--seeds", type=int, default=1)
    s = sub.add_parser("suite", help="E1-E9 + audits; reuses OUT/network if it already exists")
    s.add_argument("--out", default="runs/suite")
    s.add_argument("--seeds", type=int, default=5)
    s.add_argument("--no-audits", action="store_true")
    s.add_argument("--no-faults", action="store_true", help="skip E8 (needed for networks built from real eICU)")
    s.add_argument("--no-gate", action="store_true", help="train on hospitals that fail the DQ gate too")
    h = sub.add_parser("harmonize-eicu", help="real eICU-CRD or the open demo -> per-hospital OMOP (LOCAL ONLY)")
    h.add_argument("--eicu-dir", required=True)
    h.add_argument("--out", required=True, help="writes OUT/network; then run `harmonifl suite --out OUT --no-faults`")
    h.add_argument("--min-stays", type=int, default=100)
    sh = sub.add_parser("share", help="write RUN/shareable_summary.md: aggregates only, small cells suppressed")
    sh.add_argument("--run", required=True)
    x = sub.add_parser("crosssite-check", help="count patients with stays at >1 hospital (one aggregate number)")
    x.add_argument("--eicu-dir", required=True)
    fg = sub.add_parser("figures", help="redraw RUN/figures/*.svg from RUN/results.json")
    fg.add_argument("--run", required=True)
    sv = sub.add_parser("serve", help="HL7 CDS Hooks service for a released model (e.g. RUN/models/E7_eps3.npz)")
    sv.add_argument("--model", required=True)
    sv.add_argument("--port", type=int, default=8080)
    po = sub.add_parser("policy", help="per-hospital policy files: init defaults, or show and validate one")
    po_sub = po.add_subparsers(dest="policy_cmd", required=True)
    pi = po_sub.add_parser("init", help="write NETWORK/policies/<hospital>.json with defaults for every hospital")
    pi.add_argument("--network", required=True, help="a network directory with registry.json")
    pi.add_argument("--overwrite", action="store_true")
    ps = po_sub.add_parser("show", help="validate a policy file and print it with its hash")
    ps.add_argument("file")
    qy = sub.add_parser("query", help="federated stratified count, answered within each hospital's policy")
    qy.add_argument("--network", required=True)
    qy.add_argument("--group-by", default="age_band,sex", help="comma list of: age_band, sex, died")
    qy.add_argument("--age-band", type=int, default=10, help="requested age-band width in years")
    qy.add_argument("--epsilon", type=float, default=0.1)
    qy.add_argument("--ledger", default=None, help="ledger file (default NETWORK/../ledger.jsonl)")
    bs = sub.add_parser("build-synthetic", help="build a synthetic eICU-shaped network (one OMOP DB per hospital)")
    bs.add_argument("--out", required=True, help="writes OUT/network")
    bs.add_argument("--seed", type=int, default=0)
    bs.add_argument("--small", action="store_true", help="6 hospitals instead of the full synthetic network")
    nd = sub.add_parser("node", help="run one hospital as a separate HTTP service")
    nd_sub = nd.add_subparsers(dest="node_cmd", required=True)
    ns = nd_sub.add_parser("serve")
    ns.add_argument("--network", required=True, help="network directory with registry.json")
    ns.add_argument("--hospital", type=int, required=True)
    ns.add_argument("--port", type=int, default=9001)
    ns.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    ns.add_argument("--policy", default=None, help="default: NETWORK/policies/<hospital>.json, else defaults")
    ns.add_argument("--token", default=None, help="bearer token callers must send (or env HARMONIFL_NODE_TOKEN)")
    ns.add_argument("--ledger", default=None, help="this hospital's own ledger (default next to its database)")
    co = sub.add_parser("coordinate", help="run a federated study against hospital nodes over HTTP")
    co.add_argument("--nodes", required=True, help='nodes.json: [{"url": ..., "token": ...}, ...]')
    co.add_argument("--out", required=True)
    co.add_argument("--mode", choices=("hier", "flat"), default="hier")
    co.add_argument("--rounds", type=int, default=10)
    co.add_argument("--region-rounds", type=int, default=2)
    co.add_argument("--lr", type=float, default=0.3)
    co.add_argument("--epsilon", type=float, default=None, help="patient-level DP target; omit for no DP")
    co.add_argument("--min-k", type=int, default=3)
    co.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if a.cmd == "demo":
        experiments.main_demo(a.out, quick=True, seeds=a.seeds)
    elif a.cmd == "suite":
        experiments.run_suite(a.out, synth.SynthConfig(), seeds=tuple(range(a.seeds)),
                              audits=not a.no_audits, faults=not a.no_faults, gate=not a.no_gate)
    elif a.cmd == "harmonize-eicu":
        infos = build_network_from_eicu(a.eicu_dir, pathlib.Path(a.out) / "network", min_stays=a.min_stays)
        print(f"built {len(infos)} hospital nodes under {a.out}/network")
    elif a.cmd == "share":
        share.shareable_summary(a.run)
        print(f"wrote {a.run}/shareable_summary.md")
    elif a.cmd == "figures":
        import json

        from .figures import make_figures
        make_figures(json.loads((pathlib.Path(a.run) / "results.json").read_text()), pathlib.Path(a.run) / "figures")
        print(f"wrote {a.run}/figures/privacy_utility.svg and arms.svg")
    elif a.cmd == "serve":
        import uvicorn

        from .cds import create_app
        uvicorn.run(create_app(a.model), host="127.0.0.1", port=a.port)
    elif a.cmd == "policy":
        import json

        from . import policy
        if a.policy_cmd == "init":
            from .network import load_registry
            net = pathlib.Path(a.network)
            ids = [i.hospital_id for i in load_registry(net)]
            written = policy.write_defaults(net / "policies", ids, overwrite=a.overwrite)
            print(f"wrote {len(written)} policy files under {net / 'policies'}; edit them per hospital")
        else:
            pol = policy.Policy.load(a.file)
            print(json.dumps(pol.to_dict(), indent=2))
            print(f"valid; sha256 {pol.digest}")
    elif a.cmd == "query":
        import json

        from . import policy, query
        from .ledger import Ledger
        from .network import load_registry
        net = pathlib.Path(a.network)
        infos = load_registry(net)
        ids = [str(i.hospital_id) for i in infos]
        policies = policy.load_policies(net / "policies", ids)
        ledger = Ledger(a.ledger or net.parent / "ledger.jsonl")
        budgets = {h: policy.CountBudget.from_ledger(policies[h], ledger, h) for h in ids}
        q = query.CountQuery(group_by=tuple(x for x in a.group_by.split(",") if x), age_band_years=a.age_band,
                             epsilon=a.epsilon)
        out = query.federated_counts({str(i.hospital_id): i.db_path for i in infos}, q, policies, budgets, ledger)
        print(json.dumps({k: out[k] for k in ("combined_by_age_band_width", "refusals")}, indent=1))
    elif a.cmd == "build-synthetic":
        from .network import build_network
        cfg = synth.SynthConfig(seed=a.seed)
        if a.small:
            cfg = synth.SynthConfig(seed=a.seed, regions={"Midwest": 2, "South": 2, "West": 2}, n_unknown_region=0,
                                    stays_per_hospital=(200, 350))
        infos = build_network(synth.generate(cfg), pathlib.Path(a.out) / "network")
        print(f"built {len(infos)} synthetic hospitals under {a.out}/network")
    elif a.cmd == "node":
        import os

        import uvicorn

        from .node_service import create_app, from_network
        node = from_network(a.network, a.hospital, a.policy, a.ledger)
        token = a.token or os.environ.get("HARMONIFL_NODE_TOKEN")
        print(f"hospital {a.hospital} ({node.id}) serving on {a.host}:{a.port}; policy {node.policy.digest[:12]}")
        uvicorn.run(create_app(node, token), host=a.host, port=a.port, log_level="warning")
    elif a.cmd == "coordinate":
        import json

        from . import coordinator, fl
        from .dp import DPConfig
        from .ledger import Ledger
        out = pathlib.Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        cfg = fl.FLConfig(mode=a.mode, rounds=a.rounds, region_rounds=a.region_rounds if a.mode == "hier" else 1,
                          lr=a.lr, secagg="regional", min_k=a.min_k, seed=a.seed,
                          dp=DPConfig(a.epsilon) if a.epsilon else None)
        run = coordinator.run(coordinator.load_nodes(a.nodes), cfg, Ledger(out / "ledger.jsonl"))
        fl.save_model(out / "model.npz", run.as_run_result(), {
            "artifact_id": f"network {a.mode} seed{a.seed}", "hospitals": len(run.evaluation),
            "epsilon_max": max(run.epsilons.values()) if run.epsilons else None,
            "delta": cfg.dp.delta if cfg.dp else None, "unit_of_privacy": "patient (first ICU stay)"})
        (out / "report.md").write_text(coordinator.report(run))
        (out / "run.json").write_text(json.dumps({"history": run.history, "groups": run.groups,
                                                  "epsilons": run.epsilons, "evaluation": run.evaluation,
                                                  "bytes_per_node": run.bytes_per_node,
                                                  "seconds": run.seconds}, indent=1, default=str))
        print(coordinator.report(run))
    elif a.cmd == "crosssite-check":
        print(f"patients with stays at more than one hospital: {share.crosssite_count(a.eicu_dir)}")


if __name__ == "__main__":
    main()
