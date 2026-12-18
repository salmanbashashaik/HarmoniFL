"""The network side: run a federated study against hospital nodes over HTTP (`harmonifl coordinate`).

Mirrors `fl.run` step for step, but every hospital is a separate service (`node_service.py`):

1. ask each node for its id and region;
2. quality gate: network death-share reference by secure aggregation, then each node's pass/fail;
3. group passing hospitals by region (thin regions merged, `fl.make_groups`);
4. normalisation statistics by secure aggregation per group; mean/std sent back to every node;
5. national rounds: per region, `region_rounds` rounds of secure-aggregated local updates;
   then the national FedAvg of regional totals; federated validation loss (also secure);
6. release: best-validation-round model, each node's epsilon, the ledger, bytes moved.

With the same network, seed and configuration it produces the same model as the in-process
simulator (tested), so everything measured in the simulator carries over.
"""
from __future__ import annotations

import json
import pathlib
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import httpx
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from . import fl
from .ledger import Ledger
from .network import NodeInfo
from .node_service import API, cfg_to_dict
from .secagg import decode, merge_thin_groups


class NodeRefused(RuntimeError):
    pass


class NodeClient:
    """Talks to one hospital node. `http` is an httpx.Client (or FastAPI's TestClient in tests)."""

    def __init__(self, http: httpx.Client, token: str | None = None):
        self.http, self.token = http, token
        self.bytes = 0
        self.meta: dict = {}

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        r = self.http.request(method, f"/{API}{path}", json=body, headers=headers, timeout=600)
        self.bytes += len(r.request.content or b"") + len(r.content or b"")
        if r.status_code == 403:
            raise NodeRefused(json.dumps(r.json().get("detail")))
        r.raise_for_status()
        return r.json()

    def get(self, path):
        return self._call("GET", path)

    def post(self, path, body=None):
        return self._call("POST", path, body or {})


@dataclass
class NetworkRun:
    cfg: fl.FLConfig
    weights: np.ndarray
    best_round: int
    norm: tuple
    history: list = field(default_factory=list)
    groups: dict = field(default_factory=dict)
    gate: dict = field(default_factory=dict)
    epsilons: dict = field(default_factory=dict)
    evaluation: dict = field(default_factory=dict)
    bytes_per_node: dict = field(default_factory=dict)
    refusals: list = field(default_factory=list)
    seconds: float = 0.0

    def as_run_result(self) -> fl.RunResult:
        res = fl.RunResult(self.cfg, self.weights, self.best_round, self.history, self.groups, [],
                           epsilons=self.epsilons, bytes_up={"total_bytes_all_nodes": sum(self.bytes_per_node.values())})
        res.norm, res.seconds = self.norm, self.seconds
        return res


_counter = 0


def _context(label: str) -> str:
    global _counter
    _counter += 1
    return f"{label}|{time.time_ns()}|{_counter}"


def secure_sum(clients: dict[str, NodeClient], op: str, label: str, args: dict | None = None) -> np.ndarray:
    """One secure-aggregation round over HTTP; the coordinator only ever holds masked vectors."""
    ctx = _context(label)
    peers = {nid: c.post(f"/secagg/{ctx}/key")["public_key"] for nid, c in clients.items()}
    total = None
    for nid, c in clients.items():
        masked = np.array(c.post(f"/secagg/{ctx}/contribute", {"op": op, "peers": peers, "args": args or {}})["masked"],
                          dtype=np.uint64)
        total = masked if total is None else total + masked  # uint64 arithmetic wraps mod 2**64
    return decode(total)


def _groups(infos: dict[str, NodeInfo], ids: list[str], cfg: fl.FLConfig) -> dict[str, list[str]]:
    stand_ins = [SimpleNamespace(id=i, info=infos[i]) for i in ids]
    return {g: [m.id for m in ms] for g, ms in fl.make_groups(stand_ins, cfg).items()}


def run(clients: dict[str, NodeClient] | list[NodeClient], cfg: fl.FLConfig, ledger: Ledger | None = None,
        gate: bool = True, log=print) -> NetworkRun:
    if cfg.mode not in ("flat", "hier"):
        raise ValueError("over the network only 'flat' and 'hier' make sense (local/central are simulator baselines)")
    t0 = time.time()
    if isinstance(clients, list):
        for c in clients:
            c.meta = c.get("/info")
        clients = {c.meta["node_id"]: c for c in clients}
    else:
        for c in clients.values():
            c.meta = c.meta or c.get("/info")
    ids = sorted(clients)
    infos = {i: NodeInfo(hospital_id=clients[i].meta["hospital_id"], region=clients[i].meta["region"],
                         teaching=False, beds="", source_format="", db_path="") for i in ids}
    if ledger is not None:
        for i in ids:
            ledger.append("policy", hospital=str(infos[i].hospital_id), policy_hash=clients[i].meta["policy_hash"])

    # 1-2. quality gate with a secure-aggregated network reference
    run_ = NetworkRun(cfg, None, 0, None)
    if gate:
        ref = sum(secure_sum({m: clients[m] for m in members}, "dq_reference", f"dq|{g}")
                  for g, members in merge_thin_groups(_by_region(infos, ids), cfg.min_k).items())
        for i in ids:
            run_.gate[i] = clients[i].post("/dq", {"reference": np.round(ref).tolist()})
        ids = [i for i in ids if run_.gate[i]["passed"]]
        log(f"quality gate: {len(ids)} of {len(clients)} hospitals pass")
    groups = _groups(infos, ids, cfg)
    if cfg.mode == "hier" and any(len(m) < cfg.min_k for m in groups.values()) and cfg.thin_policy == "keep":
        log("warning: thin groups kept; hospitals whose policy requires a larger group will refuse")

    # 4. normalisation
    total = sum(secure_sum({m: clients[m] for m in members}, "norm_stats", f"norm|{g}")
                for g, members in (groups if cfg.mode == "hier" else {"all": ids}).items())
    f = len(fl.FEATURES)
    s, ss, c = total[:f], total[f:2 * f], np.maximum(total[2 * f:], 1)
    mean = s / c
    std = np.sqrt(np.maximum(ss / c - mean ** 2, 1e-12))
    std[std < 1e-6] = 1.0
    for i in ids:
        clients[i].post("/normalize", {"mean": mean.tolist(), "std": std.tolist()})
        clients[i].post("/train/setup", {"cfg": cfg_to_dict(cfg)})

    # 5. rounds
    torch.manual_seed(cfg.seed)
    w0 = parameters_to_vector(fl.make_model(cfg.model, f).parameters()).detach().numpy().astype(np.float64)
    w, best = w0.copy(), (np.inf, 0, w0.copy())
    for r in range(cfg.rounds):
        regional = {}
        for g, members in groups.items():
            w_g = w.copy()
            for tau in range(cfg.region_rounds):
                s = secure_sum({m: clients[m] for m in members}, "train", f"r{r}|t{tau}|{g}",
                               {"weights": w_g.tolist(), "round": r, "tau": tau})
                w_g = w_g + s[:-1] / s[-1]
            regional[g] = np.append(w_g * s[-1], s[-1])
        tot = sum(regional.values())
        w = tot[:-1] / tot[-1]
        num, den = secure_sum({i: clients[i] for i in ids}, "val_loss", f"val|r{r}",
                              {"weights": w.tolist(), "model": cfg.model})
        val = num / den
        run_.history.append({"round": r + 1, "val_loss": float(val)})
        if val < best[0] or not cfg.select_best:
            best = (val, r + 1, w.copy())
        log(f"round {r + 1}/{cfg.rounds}: federated validation loss {val:.4f}")

    # 6. release
    run_.weights, run_.best_round, run_.norm, run_.groups = best[2], best[1], (mean, std), groups
    run_.epsilons = {i: e for i in ids if (e := clients[i].get("/train/epsilon")["epsilon"]) is not None}
    run_.evaluation = {i: clients[i].post("/evaluate", {"weights": run_.weights.tolist(), "model": cfg.model})
                       for i in ids}
    run_.bytes_per_node = {i: clients[i].bytes for i in clients}
    run_.seconds = time.time() - t0
    if ledger is not None:
        ledger.append("model_release", artifact_id=f"network {cfg.mode} seed{cfg.seed}", mode=cfg.mode,
                      aggregation="secure aggregation over HTTP", hospitals=len(ids),
                      epsilon_max=max(run_.epsilons.values()) if run_.epsilons else None,
                      delta=cfg.dp.delta if cfg.dp else None, unit_of_privacy="patient (first ICU stay)",
                      accountant="RDP (Opacus)", sigma_min=None, sigma_max=None,
                      max_grad_norm=cfg.dp.max_grad_norm if cfg.dp else None, steps_max=None,
                      bytes_total=sum(run_.bytes_per_node.values()), seconds=round(run_.seconds, 1))
    return run_


def _by_region(infos: dict[str, NodeInfo], ids: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for i in ids:
        out.setdefault(str(infos[i].region), []).append(i)
    return out


def report(run_: NetworkRun) -> str:
    aucs = {i: e.get("auroc") for i, e in run_.evaluation.items() if e.get("auroc") is not None}
    lines = ["# Networked federation run", "",
             f"Mode: {run_.cfg.mode}; rounds: {run_.cfg.rounds} x {run_.cfg.region_rounds} regional; "
             f"best round: {run_.best_round}; {len(run_.evaluation)} hospitals trained; "
             f"{sum(not g['passed'] for g in run_.gate.values())} excluded by the quality gate.", "",
             f"- Mean per-hospital test AUROC: {np.mean(list(aucs.values())):.3f}; worst: "
             f"{min(aucs.values()):.3f}" if aucs else "- No evaluable hospitals.",
             f"- Privacy: " + (f"max epsilon {max(run_.epsilons.values()):.2f} per hospital"
                               if run_.epsilons else "no differential privacy"),
             f"- Data moved (requests + responses, all nodes): {sum(run_.bytes_per_node.values()) / 1e6:.2f} MB; "
             f"wall clock {run_.seconds:.0f} s.",
             f"- Groups: " + "; ".join(f"{g}: {len(m)} hospitals" for g, m in run_.groups.items())]
    return "\n".join(lines) + "\n"


def load_nodes(path: str | pathlib.Path) -> list[NodeClient]:
    """nodes.json: [{"url": "http://127.0.0.1:9001", "token": "..."}, ...]"""
    return [NodeClient(httpx.Client(base_url=n["url"]), n.get("token")) for n in json.loads(pathlib.Path(path).read_text())]
