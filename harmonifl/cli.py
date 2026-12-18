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
    elif a.cmd == "crosssite-check":
        print(f"patients with stays at more than one hospital: {share.crosssite_count(a.eicu_dir)}")


if __name__ == "__main__":
    main()
