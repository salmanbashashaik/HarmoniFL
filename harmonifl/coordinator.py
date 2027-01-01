"""The network side: run a federated study against hospital nodes over HTTP (`harmonifl coordinate`).

Mirrors `fl.run` step for step, but every hospital is a separate service (`node_service.py`):

1. ask each node for its id and region (over mutual TLS, it must be the hospital its certificate names);
2. quality gate: network death-share reference by secure aggregation, then each node's pass/fail;
3. group passing hospitals by region (thin regions merged, `fl.make_groups`);
4. normalisation statistics by secure aggregation per group; mean/std sent back to every node;
5. national rounds: per region, `region_rounds` rounds of secure-aggregated local updates;
   then the national FedAvg of regional totals; federated validation loss (also secure);
6. release: best-validation-round model, each node's epsilon, the ledger, bytes moved.

A node that stops answering after start-up is left out of the rest of the study, which carries on
with the others as long as every secure sum keeps its threshold and every hospital's minimum
group; the report and the ledger name it.

Without DP, with the same network, seed and configuration it produces the same model as the
in-process simulator (tested), so everything measured in the simulator carries over. Under DP each
node draws its noise from fresh randomness the coordinator can't know, so the model varies from run
to run as the simulator's varies from seed to seed; each hospital's epsilon is the same.
"""
from __future__ import annotations

import json
import pathlib
import ssl
import time
from collections import Counter
from dataclasses import dataclass, field
from types import SimpleNamespace

import httpx
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from . import fl, pki
from .dp import TRAINING_DELTA
from .ledger import Ledger
from .network import NodeInfo
from .node_service import API, cfg_to_dict
from .secagg import ThinGroupError, decode, merge_thin_groups, unmask


class NodeRefused(RuntimeError):
    pass


class NodeIdentityError(RuntimeError):
    """A node isn't the hospital its certificate names, its certificate changed, or one hospital answered twice."""


class NodeClient:
    """Talks to one hospital node. `http` is an httpx.Client (or FastAPI's TestClient in tests).

    `down` is True when the last call couldn't reach the node; `run` never calls such a node again.
    `hospital` is the hospital the node's first certificate named, for a node under the network's CA (`load_nodes`).
    """

    def __init__(self, http: httpx.Client, token: str | None = None):
        self.http, self.token = http, token
        self.bytes = 0
        self.meta: dict = {}
        self.down = False
        self.hospital: int | None = None

    def check_certificate(self, r: httpx.Response) -> None:
        """Response hook: runs while the connection that carried `r` is open, so its certificate can be read."""
        stream = r.extensions.get("network_stream")
        tls = stream.get_extra_info("ssl_object") if stream is not None else None
        named = pki.hospital_named(tls.getpeercert()) if tls is not None else None
        if named is None:
            raise NodeIdentityError(f"{r.url} came without a hospital node certificate")
        if self.hospital not in (None, named):
            raise NodeIdentityError(f"{r.url} came with hospital {named}'s certificate, not hospital {self.hospital}'s")
        self.hospital = named

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            r = self.http.request(method, f"/{API}{path}", json=body, headers=headers, timeout=600)
        except httpx.TransportError:
            self.down = True
            raise
        self.down = False
        self.bytes += len(r.request.content or b"") + len(r.content or b"")
        if r.status_code == 403:
            raise NodeRefused(json.dumps(r.json().get("detail")))
        r.raise_for_status()
        out = r.json()
        if path == "/info" and self.hospital not in (None, out["hospital_id"]):
            raise NodeIdentityError(f"{r.url} reports hospital {out['hospital_id']}, but its certificate names "
                                    f"hospital {self.hospital}")
        return out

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
    dropped: list = field(default_factory=list)  # nodes that stopped answering and were left out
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


def _each(clients: dict[str, NodeClient], call) -> dict:
    """`call(node_id, client)` for every node; a node that can't be reached drops out of the round."""
    out = {}
    for nid, c in clients.items():
        try:
            out[nid] = call(nid, c)
        except httpx.TransportError:
            pass
    return out


def secure_sum(clients: dict[str, NodeClient], op: str, label: str, args: dict | None = None) -> np.ndarray:
    """One secure-aggregation round over HTTP with double masking (`secagg.py`).

    Four calls per node: key, shares (sealed to each holder; relayed unread), contribute, reveal.
    A node that stops answering drops out. If at least t (a majority of the nodes that sent keys)
    contribute and reveal, the result is the exact sum over those that contributed. The coordinator
    only ever holds masked vectors, sealed shares and the revealed shares that remove the masks.
    """
    ctx = _context(label)
    keys = _each(clients, lambda i, c: c.post(f"/secagg/{ctx}/key"))
    t = len(keys) // 2 + 1
    sealed = _each({i: clients[i] for i in keys},
                   lambda i, c: c.post(f"/secagg/{ctx}/shares", {"keys": keys, "t": t})["shares"])
    masked = _each({i: clients[i] for i in sealed}, lambda i, c: np.array(c.post(
        f"/secagg/{ctx}/contribute", {"op": op, "args": args or {},
                                      "shares": {j: s[i] for j, s in sealed.items() if j != i}})["masked"],
        dtype=np.uint64))
    survivors = sorted(masked)
    if len(survivors) < t:
        raise ThinGroupError(f"{len(survivors)} of {len(clients)} nodes sent masked vectors; threshold t={t}")
    revealed = _each({i: clients[i] for i in survivors},
                     lambda i, c: c.post(f"/secagg/{ctx}/reveal", {"survivors": survivors})["shares"])
    if len(revealed) < t:
        raise ThinGroupError(f"{len(revealed)} of {len(survivors)} survivors revealed shares; threshold t={t}")
    total = np.zeros_like(masked[survivors[0]])
    for m in masked.values():
        total = total + m  # uint64 arithmetic wraps mod 2**64
    public = {i: bytes.fromhex(keys[i]["public_key"]) for i in sealed}
    dropped = sorted(set(sealed) - set(masked))
    return decode(unmask(total, list(revealed.values()), public, survivors, dropped, ctx.encode()))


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
        twice = {i: k for i, k in Counter(c.meta["node_id"] for c in clients).items() if k > 1}
        if twice:  # a node listed twice, or a copy of a hospital's key answering at a second address
            raise NodeIdentityError("; ".join(f"{i} answered for {k} entries in the node list"
                                              for i, k in twice.items()))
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

    def live(members) -> dict[str, NodeClient]:  # a node that stopped answering stays out of the study
        return {m: clients[m] for m in members if not clients[m].down}

    # 1-2. quality gate with a secure-aggregated network reference
    run_ = NetworkRun(cfg, None, 0, None)
    if gate:
        ref = sum(secure_sum(live(members), "dq_reference", f"dq|{g}")
                  for g, members in merge_thin_groups(_by_region(infos, ids), cfg.min_k).items())
        run_.gate = _each(live(ids), lambda i, c: c.post("/dq", {"reference": np.round(ref).tolist()}))
        ids = [i for i, verdict in run_.gate.items() if verdict["passed"]]
        log(f"quality gate: {len(ids)} of {len(clients)} hospitals pass")
    groups = _groups(infos, ids, cfg)
    if cfg.mode == "hier" and any(len(m) < cfg.min_k for m in groups.values()) and cfg.thin_policy == "keep":
        log("warning: thin groups kept; hospitals whose policy requires a larger group will refuse")

    # 4. normalisation
    total = sum(secure_sum(live(members), "norm_stats", f"norm|{g}")
                for g, members in (groups if cfg.mode == "hier" else {"all": ids}).items())
    f = len(fl.FEATURES)
    s, ss, c = total[:f], total[f:2 * f], np.maximum(total[2 * f:], 1)
    mean = s / c
    std = np.sqrt(np.maximum(ss / c - mean ** 2, 1e-12))
    std[std < 1e-6] = 1.0
    _each(live(ids), lambda i, c: (c.post("/normalize", {"mean": mean.tolist(), "std": std.tolist()}),
                                   c.post("/train/setup", {"cfg": cfg_to_dict(cfg)})))

    # 5. rounds
    torch.manual_seed(cfg.seed)
    w0 = parameters_to_vector(fl.make_model(cfg.model, f).parameters()).detach().numpy().astype(np.float64)
    w, best = w0.copy(), (np.inf, 0, w0.copy())
    for r in range(cfg.rounds):
        before = sum(c.bytes for c in clients.values())
        regional = {}
        for g, members in groups.items():
            w_g = w.copy()
            for tau in range(cfg.region_rounds):
                s = secure_sum(live(members), "train", f"r{r}|t{tau}|{g}",
                               {"weights": w_g.tolist(), "round": r, "tau": tau})
                w_g = w_g + s[:-1] / s[-1]
            regional[g] = np.append(w_g * s[-1], s[-1])
        tot = sum(regional.values())
        w = tot[:-1] / tot[-1]
        num, den = secure_sum(live(ids), "val_loss", f"val|r{r}",
                              {"weights": w.tolist(), "model": cfg.model})
        val = num / den
        payload = sum(c.bytes for c in clients.values()) - before
        run_.history.append({"round": r + 1, "val_loss": float(val), "payload_bytes": payload})
        if ledger is not None:
            ledger.append("network_round", round=r + 1, payload_bytes=payload)
        if val < best[0] or not cfg.select_best:
            best = (val, r + 1, w.copy())
        log(f"round {r + 1}/{cfg.rounds}: federated validation loss {val:.4f}")

    # 6. release
    run_.weights, run_.best_round, run_.norm, run_.groups = best[2], best[1], (mean, std), groups
    # This endpoint includes earlier DP runs. Never label a nonprivate model with their bound.
    reports = _each(live(ids), lambda i, c: c.get("/train/epsilon"))
    run_.epsilons = {i: r["epsilon"] for i, r in reports.items()
                     if cfg.dp is not None and r["epsilon"] is not None}
    run_.evaluation = _each(live(ids), lambda i, c: c.post("/evaluate", {"weights": run_.weights.tolist(),
                                                                         "model": cfg.model}))
    run_.dropped = sorted(i for i in clients if clients[i].down)
    if run_.dropped:
        log(f"left out after they stopped answering: {', '.join(run_.dropped)}")
    run_.bytes_per_node = {i: clients[i].bytes for i in clients}
    run_.seconds = time.time() - t0
    if ledger is not None:
        ledger.append("model_release", artifact_id=f"network {cfg.mode} seed{cfg.seed}", mode=cfg.mode,
                      aggregation="secure aggregation over HTTP", hospitals=len(ids), dropped=run_.dropped,
                      epsilon_max=max(run_.epsilons.values()) if run_.epsilons else None,
                      delta=TRAINING_DELTA if cfg.dp else None, unit_of_privacy="patient (first ICU stay)",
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
             f"best round: {run_.best_round}; {len(run_.evaluation)} hospitals evaluated; "
             f"{sum(not g['passed'] for g in run_.gate.values())} excluded by the quality gate.", "",
             f"- Mean per-hospital test AUROC: {np.mean(list(aucs.values())):.3f}; worst: "
             f"{min(aucs.values()):.3f}" if aucs else "- No evaluable hospitals.",
             f"- Privacy: " + (f"max epsilon {max(run_.epsilons.values()):.2f} per hospital"
                               if run_.epsilons else "no differential privacy"),
             f"- Data moved (requests + responses, all nodes): {sum(run_.bytes_per_node.values()) / 1e6:.2f} MB; "
             f"wall clock {run_.seconds:.0f} s.",
             f"- Groups: " + "; ".join(f"{g}: {len(m)} hospitals" for g, m in run_.groups.items())]
    if run_.dropped:
        lines.append(f"- Stopped answering and left out of the rest of the study: {', '.join(run_.dropped)} "
                     "(not evaluated; each one's own ledger lists what it released)")
    lines += ["", "## Round payloads (training and validation, excluding HTTP headers)", ""]
    lines.extend(f"- Round {entry['round']} moved {entry['payload_bytes']:,} bytes"
                 for entry in run_.history if "payload_bytes" in entry)
    return "\n".join(lines) + "\n"


def load_nodes(path: str | pathlib.Path) -> list[NodeClient]:
    """nodes.json: [{"url": "https://127.0.0.1:9001", "token": "...", "ca": "pki/ca.pem",
    "cert": "pki/coordinator.pem", "key": "pki/coordinator.key"}, ...]; only "url" is required.

    With "ca", the coordinator trusts only node certificates that CA signed, and with "cert" and "key" it
    shows its own client certificate (mutual TLS, `harmonifl pki init`). File paths are relative to nodes.json.
    Every node certificate from that CA names a hospital, and all of them name the same hosts, so the host alone
    doesn't say which hospital answered: the first certificate a node shows fixes its hospital, every later
    response must come with a certificate for the same hospital, and the node must report that hospital in /info.
    """
    path = pathlib.Path(path)
    clients = []
    for n in json.loads(path.read_text()):
        c = NodeClient(httpx.Client(base_url=n["url"], verify=_tls(n, path.parent)), n.get("token"))
        if "ca" in n:
            c.http.event_hooks["response"].append(c.check_certificate)
        clients.append(c)
    return clients


def _tls(n: dict, base: pathlib.Path) -> ssl.SSLContext | bool:
    if "ca" not in n:
        return True  # httpx's default: the public CAs, for https URLs
    ctx = ssl.create_default_context(cafile=base / n["ca"])
    if "cert" in n:
        ctx.load_cert_chain(base / n["cert"], base / n["key"])
    return ctx
