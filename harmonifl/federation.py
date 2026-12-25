"""Loopback federation demo. Each worker opens one synthetic OMOP database."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from contextlib import ExitStack, contextmanager
from multiprocessing.connection import Client, Listener
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import torch

from . import cohort, fl, synth
from .ledger import Ledger
from .network import build_network
from .study_policy import LocalStudy, Policy, STUDY
from .vocab import Vocabulary


def _worker(info, device, address, key):
    torch.set_num_threads(1)
    study = LocalStudy(info, device)
    with Listener(("127.0.0.1", 0), authkey=key) as server:
        address.send(server.address)
        address.close()
        with server.accept() as sock:
            while sock.poll(180):
                try:
                    req = json.loads(sock.recv_bytes(65536))
                except EOFError:
                    break
                reply = study.handle(req)
                sock.send_bytes(json.dumps(reply, allow_nan=False).encode())


@contextmanager
def connect(info, device):
    ctx = mp.get_context("spawn")
    rx, tx = ctx.Pipe(duplex=False)
    key = os.urandom(32)
    process = ctx.Process(target=_worker, args=(info, device, tx, key))
    process.start()
    tx.close()
    try:
        if not rx.poll(120):
            raise TimeoutError("Hospital startup timed out")
        with Client(rx.recv(), authkey=key) as sock:
            def call(action, **kwargs):
                request = {"action": action, "study": STUDY, **kwargs}
                sock.send_bytes(json.dumps(request, allow_nan=False).encode())
                if not sock.poll(120):
                    raise TimeoutError(f"Hospital {info.hospital_id} did not respond")
                return json.loads(sock.recv_bytes(65536))
            yield call
    finally:
        rx.close()
        process.join(5)
        if process.is_alive():
            process.terminate()
            process.join()


def _public_scale(home):
    """Independent public fixture, never a training or held-out hospital."""
    cfg = synth.SynthConfig(seed=2027, regions={"South": 1}, n_unknown_region=0,
                            stays_per_hospital=(400, 500))
    info, = build_network(synth.generate(cfg), home)
    with duckdb.connect(info.db_path, read_only=True) as con:
        node = fl.Node(info, cohort.build(con, Vocabulary()))
    return fl.federated_normalization([node], {"public": [node]}, False)


def _fixture(home, policies):
    cfg = synth.SynthConfig(seed=3, regions={"Midwest": 2, "South": 2, "West": 1},
                            n_unknown_region=0, stays_per_hospital=(250, 450))
    infos = build_network(synth.generate(cfg), home)
    for info in infos:
        db = Path(info.db_path)
        policy = policies[info.hospital_id]
        (db.parent / "policy.json").write_text(policy.model_dump_json(indent=2))
        with duckdb.connect(str(db)) as con:
            # Explicit synthetic decisions, including opt-outs. Missing rows deny access.
            con.execute("""CREATE TABLE study_consent (
                person_id BIGINT, purpose VARCHAR, granted BOOLEAN, PRIMARY KEY(person_id, purpose))""")
            con.execute("""INSERT INTO study_consent SELECT person_id, ?, person_id % 7 <> 0
                           FROM person ORDER BY person_id""", [STUDY])
    return infos


def compare(clients, mean, std, rounds):
    status = {}
    for hid, call in clients.items():
        status[hid] = call("start", mean=mean.tolist(), std=std.tolist())
        status[hid]["feasibility"] = call("query")
    target = max(clients)
    sources = sorted(h for h in clients if h != target and status[h]["train"])
    if len(sources) < 2 or not status[target]["score"]:
        raise ValueError("Need two permitted training sites and an eligible evaluation site")
    rows = {}
    for method, order in (("equal_site_average", sources), ("forward", sources), ("reverse", sources[::-1])):
        w = np.zeros(len(cohort.FEATURES) + 1)
        for r in range(rounds):
            updates = []
            for hid in order:
                reply = clients[hid]("fit", round=r, weights=w.tolist())
                if "weights" not in reply:
                    raise PermissionError(f"Hospital {hid} declined model transfer")
                updates.append(np.asarray(reply["weights"]))
                if method != "equal_site_average":
                    w = updates[-1]
            if method == "equal_site_average":
                w = np.mean(updates, axis=0)
        score = clients[target]("score", weights=w.tolist())
        if "blocked" in score:
            raise PermissionError("Evaluation refused")
        rows[method] = {"sources": order, **score}
    return {"source": "synthetic", "held_out": target, "rounds": rounds, "sites": status, "results": rows}


def run(out: Path, rounds=3, device="cpu", policy_path=None):
    if rounds < 1 or device not in ("cpu", "cuda"):
        raise ValueError("Specify positive rounds and cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Run with --device cpu")
    path = policy_path or Path(__file__).with_name("demo_policies.json")
    rules = [Policy.model_validate(p) for p in json.loads(path.read_text())]
    policies = {p.hospital: p for p in rules}
    if len(rules) != 5 or set(policies) != set(range(1, 6)) or any(p.study != STUDY for p in rules):
        raise ValueError("Provide one matching study policy for each of hospitals 1 through 5")
    if policies[5].train:
        raise ValueError("Hospital 5 is reserved for evaluation only")
    if any(p.train and p.export_weights and p.max_updates < 3 * rounds for p in rules):
        raise ValueError("The three comparisons exceed a participating hospital's update limit")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        mean, std = _public_scale(Path(tmp) / "public")
        infos = _fixture(Path(tmp) / "network", policies)
        with ExitStack() as stack:
            clients = {i.hospital_id: stack.enter_context(connect(i, device)) for i in infos}
            report = compare(clients, mean, std, rounds)
        for i in infos:
            log = Ledger(Path(i.db_path).parent / "releases.jsonl")
            if not log.verify():
                raise RuntimeError("Release log failed verification")
            report["sites"][i.hospital_id]["releases"] = [e["kind"] for e in log.entries()]
    report["device"] = device
    (out / "federation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    Ledger(out / "federation_ledger.jsonl").append("synthetic_evaluation", artifact_id="federation.json",
                                                  rounds=rounds, device=device, protected_weights=False)
    return report
