"""Command line: `harmonifl demo`, `harmonifl suite`, `harmonifl harmonize-eicu`, `harmonifl policy`, ..."""
from __future__ import annotations

import argparse
import pathlib

from . import calstudy, experiments, pki, share, synth
from .diagnoses import DIAGNOSES
from .network import build_network_from_eicu, preflight_eicu
from .query import ANY


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="harmonifl", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="quick end-to-end run on a small synthetic network (minutes on a laptop)")
    d.add_argument("--out", default="runs/demo")
    d.add_argument("--seeds", type=int, default=1)
    live = sub.add_parser("federate", help="start five local hospital processes for a synthetic study")
    live.add_argument("--out", type=pathlib.Path, default=pathlib.Path("runs/federation"))
    live.add_argument("--policies", type=pathlib.Path)
    live.add_argument("--rounds", type=int, default=3)
    live.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ho = sub.add_parser("holdout", help="compare FedAvg and sequential training on unseen synthetic hospitals")
    ho.add_argument("--out", default="runs/holdout")
    ho.add_argument("--seeds", type=int, default=3)
    ho.add_argument("--extended", action="store_true", help="include pooled, surrogate, shuffled and retention")
    ho.add_argument("--local-calibration", action="store_true",
                    help="also compare raw and site-adjusted scores on the target test split")
    ho.add_argument("--networks", type=int, default=1)
    ho.add_argument("--network-start", type=int, default=3, help="first synthetic network seed")
    ho.add_argument("--rounds", type=int, default=5)
    fault = sub.add_parser("faults", help="paired synthetic E8 quality and training noise comparison")
    fault.add_argument("--out", type=pathlib.Path, default=pathlib.Path("runs/faults"))
    fault.add_argument("--seeds", type=int, default=5)
    s = sub.add_parser("suite", help="E1-E9 + audits; reuses OUT/network if it already exists")
    s.add_argument("--out", default="runs/suite")
    s.add_argument("--seeds", type=int, default=5)
    s.add_argument("--no-audits", action="store_true")
    s.add_argument("--no-faults", action="store_true", help="skip E8 (needed for networks built from real eICU)")
    s.add_argument("--no-gate", action="store_true", help="train on hospitals that fail the DQ gate too")
    s.add_argument("--no-synthetic", action="store_true", help="skip E12 (pooled DP synthetic data)")
    cs = sub.add_parser("calibration", help="E13: per-hospital cost of patient-level DP, and what on-site "
                                            "recalibration repairs; reuses OUT/network if it exists")
    cs.add_argument("--out", required=True)
    cs.add_argument("--seeds", type=int, default=5)
    h = sub.add_parser("harmonize-eicu", help="real eICU-CRD or the open demo -> per-hospital OMOP (LOCAL ONLY)")
    h.add_argument("--eicu-dir", required=True)
    h.add_argument("--out", required=True, help="writes OUT/network; then run `harmonifl suite --out OUT --no-faults --no-audits`")
    h.add_argument("--min-stays", type=int, default=100)
    pf = sub.add_parser("preflight-eicu", help="before harmonize-eicu: the columns it reads, free disk, memory")
    pf.add_argument("--eicu-dir", required=True)
    pf.add_argument("--out", required=True, help="the --out you will give harmonize-eicu")
    pf.add_argument("--min-free-gib", type=float, default=10, help="from docs/12's full-size rehearsal")
    pf.add_argument("--min-memory-gib", type=float, default=8, help="from docs/12's full-size rehearsal")
    sh = sub.add_parser("share", help="write RUN/shareable_summary.md: aggregates only, small cells suppressed")
    sh.add_argument("--run", required=True)
    gr = sub.add_parser("gate-report", help="write OUT/gate_report.md: how many hospitals fail each quality check, "
                                            "no model results; reads OUT/network")
    gr.add_argument("--out", required=True)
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
    preview = sub.add_parser("preview", help="interpret a count request without querying patient data")
    preview.add_argument("question")
    scope = preview.add_mutually_exclusive_group(required=True)
    scope.add_argument("--policy")
    scope.add_argument("--network", type=pathlib.Path)
    preview.add_argument("--ledger", type=pathlib.Path, help="existing count ledger for a network preview")
    preview.add_argument("--epsilon", type=float, default=0.1)
    preview.add_argument("--model", help="folder with a chat model that rewords questions the rules can't read")
    qy = sub.add_parser("query", help="federated stratified count, answered within each hospital's policy")
    qy.add_argument("--network", required=True)
    qy.add_argument("--measure", choices=["patient_count"], default="patient_count")
    qy.add_argument("--min-age", type=int, default=18)
    qy.add_argument("--min-icu-hours", type=int, default=24)
    qy.add_argument("--group-by", default="age_band,sex", help="comma list of: age_band, sex, died, diagnosis")
    qy.add_argument("--diagnosis", choices=[*DIAGNOSES, ANY], help="count only patients with this diagnosis recorded; with "
                    "`diagnosis` in --group-by, compare them with everyone else")
    qy.add_argument("--age-band", type=int, default=10, help="requested age-band width in years")
    qy.add_argument("--epsilon", type=float, default=0.1)
    qy.add_argument("--ledger", default=None, help="ledger file (default NETWORK/../ledger.jsonl)")
    bs = sub.add_parser("build-synthetic", help="build a synthetic eICU-shaped network (one OMOP DB per hospital)")
    bs.add_argument("--out", required=True, help="writes OUT/network")
    bs.add_argument("--seed", type=int, default=0)
    bs.add_argument("--small", action="store_true", help="6 hospitals instead of the full synthetic network")
    pk = sub.add_parser("pki", help="certificates for mutual TLS between hospital nodes and the coordinator")
    pk_sub = pk.add_subparsers(dest="pki_cmd", required=True)
    pk_init = pk_sub.add_parser("init", help="write OUT/ca.pem, a certificate per hospital and one for the coordinator")
    pk_init.add_argument("--network", required=True, help="a network directory with registry.json")
    pk_init.add_argument("--out", required=True)
    pk_init.add_argument("--hosts", default=",".join(pki.HOSTS), help="names the node certificates are valid for")
    pk_init.add_argument("--requests", default=None, help="signing requests from `pki request`: each one found is "
                                                          "signed, and its sender keeps its own key")
    pk_req = pk_sub.add_parser("request", help="make your own key and a signing request for `pki init`")
    who = pk_req.add_mutually_exclusive_group(required=True)
    who.add_argument("--hospital", type=int, help="the hospital you run")
    who.add_argument("--coordinator", action="store_true", help="you run the coordinator")
    pk_req.add_argument("--out", required=True, help="where your key stays")
    nd = sub.add_parser("node", help="run one hospital as a separate HTTP service")
    nd_sub = nd.add_subparsers(dest="node_cmd", required=True)
    ns = nd_sub.add_parser("serve")
    ns.add_argument("--network", required=True, help="network directory with registry.json")
    ns.add_argument("--hospital", type=int, required=True)
    ns.add_argument("--port", type=int, default=9001)
    ns.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    ns.add_argument("--policy", default=None, help="default: NETWORK/policies/<hospital>.json, else defaults")
    ns.add_argument("--token", default=None, help="bearer token callers must send (or env HARMONIFL_NODE_TOKEN)")
    ns.add_argument("--study", help="require local steward approval for this synthetic study description")
    ns.add_argument("--ledger", default=None, help="this hospital's own ledger (default next to its database)")
    ns.add_argument("--tls-cert", default=None, help="this node's certificate from `pki init`: serve mutual TLS")
    ns.add_argument("--tls-key", default=None, help="this node's private key")
    ns.add_argument("--tls-ca", default=None, help="the network CA; callers need a client certificate it signed")
    co = sub.add_parser("coordinate", help="run a federated study against hospital nodes over HTTP")
    co.add_argument("--nodes", required=True, help='nodes.json: [{"url": ..., "token": ..., "ca": ..., "cert": ..., '
                                                   '"key": ...}, ...]')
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
    elif a.cmd == "federate":
        from .federation import run

        result = run(a.out, a.rounds, a.device, a.policies)
        for arm, stats in result["results"].items():
            print(arm, stats)
        print(f"wrote {a.out}/federation.json")
    elif a.cmd == "holdout":
        from .holdout import run_holdout

        if min(a.seeds, a.rounds, a.networks) < 1:
            p.error("--seeds, --networks and --rounds must be positive")
        if a.network_start < 0:
            p.error("--network-start must be nonnegative")
        result = run_holdout(pathlib.Path(a.out), a.seeds, a.rounds, a.extended, a.networks,
                             local_calibration=a.local_calibration, network_start=a.network_start)
        for arm, stats in result["summary"].items():
            print(arm, stats)
        print(f"wrote {a.out}/holdout.json")
    elif a.cmd == "faults":
        from .fault_study import fault_demo

        if a.seeds < 1:
            p.error("--seeds must be positive")
        fault_demo(a.out, a.seeds)
    elif a.cmd == "suite":
        experiments.run_suite(a.out, synth.SynthConfig(), seeds=tuple(range(a.seeds)),
                              audits=not a.no_audits, faults=not a.no_faults, gate=not a.no_gate,
                              synthetic=not a.no_synthetic)
    elif a.cmd == "calibration":
        calstudy.run(a.out, seeds=range(a.seeds), clip_norms=(1.0, 5.0))
        print(f"wrote {a.out}/calibration_study.md (aggregates only); calibration_hospitals_PRIVATE.json stays private")
    elif a.cmd == "harmonize-eicu":
        infos = build_network_from_eicu(a.eicu_dir, pathlib.Path(a.out) / "network", min_stays=a.min_stays)
        print(f"built {len(infos)} hospital nodes under {a.out}/network")
    elif a.cmd == "preflight-eicu":
        problems = preflight_eicu(a.eicu_dir, a.out, a.min_free_gib, a.min_memory_gib)
        for problem in problems:
            print(f"preflight: {problem}")
        if problems:
            raise SystemExit(1)
        print("preflight passed: every column harmonize-eicu reads is there, and enough free disk and memory")
    elif a.cmd == "share":
        share.shareable_summary(a.run)
        print(f"wrote {a.run}/shareable_summary.md")
    elif a.cmd == "gate-report":
        from .gate_report import gate_report

        gate_report(a.out)
        print(f"wrote {a.out}/gate_report.md")
    elif a.cmd == "figures":
        import json

        from .figures import make_figures
        make_figures(json.loads((pathlib.Path(a.run) / "results.json").read_text()), pathlib.Path(a.run) / "figures")
        print(f"wrote {a.run}/figures/privacy_utility.svg, arms.svg and reliability.svg")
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
    elif a.cmd == "preview":
        import json

        from .intent import network_preview, suggest
        from .policy import Policy
        from .reworder import Reworder
        if a.ledger and not a.network:
            p.error("--ledger requires --network")
        reword = Reworder(a.model) if a.model else None
        if a.network:
            result = network_preview(a.question, a.network, a.epsilon, a.ledger, reword)
        else:
            result = suggest(a.question, Policy.load(a.policy), epsilon=a.epsilon, reword=reword)
        print(json.dumps(result, indent=2))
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
        try:
            q = query.CountQuery.from_dict(dict(group_by=a.group_by.split(",") if a.group_by else [],
                age_band_years=a.age_band, measure=a.measure, epsilon=a.epsilon, diagnosis=a.diagnosis,
                cohort=dict(min_age=a.min_age, min_icu_hours=a.min_icu_hours)))
        except ValueError as exc:
            p.error(str(exc))
        out = query.federated_counts({str(i.hospital_id): i.db_path for i in infos}, q, policies, budgets, ledger)
        # Show the policy decision without adding a second copy of each site's cells.
        sites = {hid: {k: v for k, v in site.items() if k != "cells"}
                 for hid, site in out["per_hospital"].items()}
        print(json.dumps({**out, "per_hospital": sites}, indent=1))
    elif a.cmd == "build-synthetic":
        from .network import build_network
        cfg = synth.SynthConfig(seed=a.seed)
        if a.small:
            cfg = synth.SynthConfig(seed=a.seed, regions={"Midwest": 2, "South": 2, "West": 2}, n_unknown_region=0,
                                    stays_per_hospital=(200, 350))
        infos = build_network(synth.generate(cfg), pathlib.Path(a.out) / "network")
        print(f"built {len(infos)} synthetic hospitals under {a.out}/network")
    elif a.cmd == "pki" and a.pki_cmd == "request":
        name = "coordinator" if a.coordinator else f"hospital-{a.hospital}"
        fp = pki.request(a.out, name)
        print(f"wrote {a.out}/{name}.key (keep it) and {a.out}/{name}.csr (send it to whoever runs `pki init`); "
              f"key fingerprint sha256:{fp}")
    elif a.cmd == "pki":
        from .network import load_registry
        ids = [i.hospital_id for i in load_registry(a.network)]
        signed = pki.init(a.out, ids, tuple(h for h in a.hosts.split(",") if h), a.requests)
        for name, fp in signed.items():
            print(f"signed {name}'s own key, fingerprint sha256:{fp}: check it with {name} before sending the certificate")
        print(f"wrote a CA, {len(ids)} hospital certificates and a coordinator certificate under {a.out}")
    elif a.cmd == "node":
        import os
        import ssl

        import uvicorn

        from .node_service import create_app, from_network
        tls = {"ssl_certfile": a.tls_cert, "ssl_keyfile": a.tls_key, "ssl_ca_certs": a.tls_ca}
        if any(tls.values()) and not all(tls.values()):  # never fall back to plain HTTP by accident
            p.error("--tls-cert, --tls-key and --tls-ca go together (mutual TLS)")
        token = a.token or os.environ.get("HARMONIFL_NODE_TOKEN")
        if a.host not in ("localhost", "127.0.0.1", "::1") and not (token or "").strip():
            p.error("Set HARMONIFL_NODE_TOKEN before listening outside loopback")
        password = os.environ.get("HARMONIFL_STEWARD_PASSWORD", "")
        if a.study is not None and (not a.study.strip() or a.host != "127.0.0.1" or
                                    len(password) < 24 or not password.isascii() or not (token or "").strip()):
            p.error("Steward mode needs loopback, a study, a node token and a random 24+ character ASCII password")
        node = from_network(a.network, a.hospital, a.policy, a.ledger)
        print(f"hospital {a.hospital} ({node.id}) serving on {a.host}:{a.port}; policy {node.policy.digest[:12]}")
        app = create_app(node, token, study=a.study)
        if a.study:
            from .steward import console
            app.mount("/steward", console({"local": a.study}, node.ledger, node.policy, password))
        uvicorn.run(app, host=a.host, port=a.port, log_level="warning",
                    **(dict(tls, ssl_cert_reqs=ssl.CERT_REQUIRED) if a.tls_ca else {}))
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
                                                  "bytes_per_node": run.bytes_per_node, "dropped": run.dropped,
                                                  "seconds": run.seconds}, indent=1, default=str))
        print(coordinator.report(run))
    elif a.cmd == "crosssite-check":
        print(f"patients with stays at more than one hospital: {share.crosssite_count(a.eicu_dir)}")


if __name__ == "__main__":
    main()
