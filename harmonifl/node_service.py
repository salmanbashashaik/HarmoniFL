"""One hospital as a separate service: `harmonifl node serve`.

The node holds its own OMOP database and policy, and answers a small HTTP API. Nothing it
returns is a patient row: every response is a pass/fail summary, a noisy count, an evaluation
summary, or a *masked* vector for secure aggregation.

Secure aggregation over the network (pairwise masking, as in `secagg.py`):

1. The coordinator asks each member of a group for a one-time public key for a context
   (`POST /v1/secagg/{context}/key`).
2. It sends every member the group's public keys plus the operation
   (`POST /v1/secagg/{context}/contribute`). The node computes its vector, masks it with the
   pairwise masks, returns the masked vector, and deletes the private key.
3. The coordinator adds the masked vectors; the masks cancel and only the group total remains.

The node refuses: a context it has already used (masks must never be reused), a group smaller
than its policy's `min_secagg_k` (so a coordinator can't isolate it), and anything its policy
doesn't allow. Every release is written to the hospital's *own* ledger.
"""
from __future__ import annotations

import pathlib
from dataclasses import asdict

import duckdb
import numpy as np
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from fastapi import FastAPI, Header, HTTPException

from . import cohort, dp as dpmod, dq, fl, query
from .ledger import Ledger
from .network import NodeInfo, load_registry
from .policy import CountBudget, Policy, PolicyRefusal
from .secagg import Client
from .vocab import Vocabulary

API = "v1"


def cfg_from_dict(d: dict) -> fl.FLConfig:
    d = dict(d)
    dpd = d.pop("dp", None)
    return fl.FLConfig(**d, dp=dpmod.DPConfig(**dpd) if dpd else None)


def cfg_to_dict(cfg: fl.FLConfig) -> dict:
    return asdict(cfg)


class HospitalNode:
    """Everything one hospital does, independent of HTTP (so it can be tested directly)."""

    def __init__(self, info: NodeInfo, policy: Policy | None = None, ledger_path: str | pathlib.Path | None = None):
        self.info = info
        self.policy = policy or Policy(hospital_id=str(info.hospital_id))
        self.vocab = Vocabulary()
        con = duckdb.connect(info.db_path, read_only=True)
        self.frame = cohort.build(con, self.vocab, cohort.CohortSpec(first_stay_only=True))
        con.close()
        self.node = fl.Node(info, self.frame)
        self.id = self.node.id
        self.ledger = Ledger(ledger_path or pathlib.Path(info.db_path).with_suffix(".ledger.jsonl"))
        self.ledger.append("policy", hospital=self.policy.hospital_id, policy_hash=self.policy.digest,
                           policy=self.policy.to_dict())
        self._keys: dict[str, X25519PrivateKey] = {}
        self._used: set[str] = set()
        self.cfg: fl.FLConfig | None = None

    # ---- plain endpoints ------------------------------------------------------------------------
    def info_public(self) -> dict:
        return {"node_id": self.id, "hospital_id": self.info.hospital_id, "region": self.info.region,
                "policy_hash": self.policy.digest, "features": len(fl.FEATURES)}

    def dq_gate(self, reference: list[float]) -> dict:
        self.policy.check_output("dq_summary")
        con = duckdb.connect(self.info.db_path, read_only=True)
        checks = dq.local_checks(con, self.vocab) + dq.reference_checks(con, np.asarray(reference, float))
        con.close()
        out = dq.gate(checks)
        self.ledger.append("release", what="dq_summary", passed=out["passed"], policy_hash=self.policy.digest)
        return out

    def normalize(self, mean: list[float], std: list[float]) -> None:
        self.node.set_normalization(np.asarray(mean), np.asarray(std))

    def setup_training(self, cfg: dict) -> None:
        self.cfg = cfg_from_dict(cfg)
        fl._setup_dp([self.node], self.cfg)

    def epsilon(self) -> float | None:
        eps = fl._epsilons([self.node], self.cfg).get(self.id) if self.cfg else None
        if eps is not None:
            self.ledger.append("release", what="model updates (training finished)", epsilon=eps,
                               delta=self.cfg.dp.delta, unit_of_privacy="patient (first ICU stay)",
                               policy_hash=self.policy.digest)
        return eps

    def evaluate(self, weights: list[float], model: str) -> dict:
        self.policy.check_output("stats")
        p = fl.predict(model, np.asarray(weights), self.node.X["test"])
        out = fl.summarize(self.node.y["test"], p)
        self.ledger.append("release", what="evaluation summary on the test split", policy_hash=self.policy.digest)
        return out

    def count(self, q: dict, seed: int = 0) -> dict:
        cq = query.CountQuery(group_by=tuple(q.get("group_by", ())), age_band_years=q.get("age_band_years", 10),
                              epsilon=q.get("epsilon", 0.1))
        con = duckdb.connect(self.info.db_path, read_only=True)
        try:
            out = query.answer(con, cq, self.policy, CountBudget.from_ledger(self.policy, self.ledger, self.id),
                               np.random.default_rng(seed))
        finally:
            con.close()
        self.ledger.append("dp_count", node=self.id, query="stratified_count", spec=cq.to_dict(), epsilon=cq.epsilon,
                           mechanism="Laplace", sensitivity=1, policy_hash=self.policy.digest)
        return out

    # ---- secure aggregation -------------------------------------------------------------------
    def secagg_key(self, context: str) -> str:
        if context in self._used or context in self._keys:
            raise PolicyRefusal(self.policy.hospital_id, "secagg", f"context {context!r} already used")
        self._keys[context] = X25519PrivateKey.generate()
        return self._keys[context].public_key().public_bytes(serialization.Encoding.Raw,
                                                              serialization.PublicFormat.Raw).hex()

    def _vector(self, op: str, args: dict, group_size: int) -> np.ndarray:
        if op == "dq_reference":
            self.policy.check_output("dq_summary")
            con = duckdb.connect(self.info.db_path, read_only=True)
            v = dq.reference_contribution(con)
            con.close()
            return v
        if op == "norm_stats":
            self.policy.check_output("stats")
            return self.node.stats_contribution()
        if op == "val_loss":
            self.policy.check_output("stats")
            n = self.node
            return np.array([fl.bce(n.y["val"], fl.predict(args["model"], np.asarray(args["weights"]), n.X["val"]))
                             * n.n("val"), n.n("val")])
        if op == "train":
            if self.cfg is None:
                raise HTTPException(409, "call /v1/train/setup first")
            eps = self.cfg.dp.epsilon if self.cfg.dp is not None else None
            self.policy.check_training(eps, group_size)
            w_g = np.asarray(args["weights"], dtype=np.float64)
            seed = fl._seed(self.cfg.seed, args["round"], args["tau"], self.id)
            w_i = fl.local_train(self.node, w_g, self.cfg, round_seed=seed)
            return np.append((w_i - w_g) * self.node.n(), self.node.n())
        raise HTTPException(400, f"unknown operation {op!r}")

    def secagg_contribute(self, context: str, op: str, peers: dict[str, str], args: dict) -> list[int]:
        if context not in self._keys:
            raise HTTPException(409, f"no key for context {context!r}; call key first")
        if self.id not in peers:
            raise HTTPException(400, "peers must include this node's own public key")
        if len(peers) < self.policy.min_secagg_k:
            raise PolicyRefusal(self.policy.hospital_id, "min_secagg_k",
                                f"aggregation group of {len(peers)} < required {self.policy.min_secagg_k}")
        sk = self._keys.pop(context)
        self._used.add(context)
        x = self._vector(op, args, len(peers))
        client = Client.__new__(Client)
        client.id, client._sk = self.id, sk
        masked = client.masked_input(x, {k: bytes.fromhex(v) for k, v in peers.items()}, context.encode())
        self.ledger.append("release", what=f"masked {op} vector", context=context, group_size=len(peers),
                           policy_hash=self.policy.digest)
        return [int(v) for v in masked]


def create_app(node: HospitalNode, token: str | None = None) -> FastAPI:
    app = FastAPI(title=f"HarmoniFL node {node.id}")

    def auth(authorization: str | None):
        if token and authorization != f"Bearer {token}":
            raise HTTPException(401, "missing or wrong bearer token")

    def refusal(e: PolicyRefusal):
        node.ledger.append("refusal", **e.to_dict(), policy_hash=node.policy.digest)
        raise HTTPException(403, e.to_dict())

    @app.get(f"/{API}/info")
    def info(authorization: str | None = Header(None)):
        auth(authorization)
        return node.info_public()

    @app.post(f"/{API}/dq")
    def dq_gate(body: dict, authorization: str | None = Header(None)):
        auth(authorization)
        try:
            return node.dq_gate(body["reference"])
        except PolicyRefusal as e:
            refusal(e)

    @app.post(f"/{API}/normalize")
    def normalize(body: dict, authorization: str | None = Header(None)):
        auth(authorization)
        node.normalize(body["mean"], body["std"])
        return {"ok": True}

    @app.post(f"/{API}/train/setup")
    def setup(body: dict, authorization: str | None = Header(None)):
        auth(authorization)
        node.setup_training(body["cfg"])
        return {"ok": True}

    @app.get(f"/{API}/train/epsilon")
    def epsilon(authorization: str | None = Header(None)):
        auth(authorization)
        return {"epsilon": node.epsilon()}

    @app.post(f"/{API}/evaluate")
    def evaluate(body: dict, authorization: str | None = Header(None)):
        auth(authorization)
        try:
            return node.evaluate(body["weights"], body["model"])
        except PolicyRefusal as e:
            refusal(e)

    @app.post(f"/{API}/count")
    def count(body: dict, authorization: str | None = Header(None)):
        auth(authorization)
        try:
            return node.count(body["query"], body.get("seed", 0))
        except PolicyRefusal as e:
            refusal(e)

    @app.post(f"/{API}/secagg/{{context}}/key")
    def key(context: str, authorization: str | None = Header(None)):
        auth(authorization)
        try:
            return {"public_key": node.secagg_key(context)}
        except PolicyRefusal as e:
            refusal(e)

    @app.post(f"/{API}/secagg/{{context}}/contribute")
    def contribute(context: str, body: dict, authorization: str | None = Header(None)):
        auth(authorization)
        try:
            return {"masked": node.secagg_contribute(context, body["op"], body["peers"], body.get("args", {}))}
        except PolicyRefusal as e:
            refusal(e)

    return app


def from_network(network_dir: str | pathlib.Path, hospital_id: int, policy_file: str | None = None,
                 ledger_path: str | None = None) -> HospitalNode:
    infos = {i.hospital_id: i for i in load_registry(network_dir)}
    if hospital_id not in infos:
        raise SystemExit(f"hospital {hospital_id} is not in {network_dir}/registry.json")
    default_policy = pathlib.Path(network_dir) / "policies" / f"{hospital_id}.json"
    pol_path = pathlib.Path(policy_file) if policy_file else default_policy
    pol = Policy.load(pol_path) if pol_path.exists() else Policy(hospital_id=str(hospital_id))
    return HospitalNode(infos[hospital_id], pol, ledger_path)
