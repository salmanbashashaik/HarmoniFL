"""One hospital as a separate service: `harmonifl node serve`.

The node holds its own OMOP database and policy, and answers a small HTTP API. Nothing it
returns is a patient row: every response is a pass/fail summary, a noisy count, an evaluation
summary (its test-set size and death rate only if no count under `min_cell` follows from them), or a
*masked* vector for secure aggregation.

Secure aggregation over the network (double masking, as in `secagg.py`), one context per sum:

1. `POST /v1/secagg/{context}/key`: the node makes fresh mask and encryption key pairs and a
   self-mask seed, and returns the two public keys.
2. `POST /v1/secagg/{context}/shares` `{keys, t}`: given the group's public keys, the node
   Shamir-shares its mask key and seed (t of n) and returns each share encrypted to its holder.
3. `POST /v1/secagg/{context}/contribute` `{op, shares, args}`: the node opens the shares
   addressed to it, computes its vector and returns it double-masked. The senders of those
   shares, plus the node, are the group it masks with.
4. `POST /v1/secagg/{context}/reveal` `{survivors}`: the node returns its share of each
   survivor's seed and of each dropped member's key, then deletes the round.

The coordinator adds the masked vectors and removes the masks with the revealed shares; only the
total of the hospitals that answered remains. The node refuses: a context it has already used
(masks must never be reused), a threshold that isn't a majority, a group or a set of survivors
smaller than its policy's `min_secagg_k` (so a coordinator can't isolate it), and anything its
policy doesn't allow. Every release is written to the hospital's *own* ledger.
"""
from __future__ import annotations

import math
import pathlib
import secrets
import sys
import threading
from dataclasses import asdict, replace
from types import SimpleNamespace

import duckdb
import numpy as np
from fastapi import FastAPI, Header, HTTPException

from . import cohort, dp as dpmod, dq, fl, query
from .ledger import Ledger
from .network import NodeInfo, load_registry
from .policy import CountBudget, Policy, PolicyRefusal, finite_number
from .secagg import Client
from .vocab import Vocabulary

API = "v1"


def cfg_from_dict(d: dict) -> fl.FLConfig:
    if not isinstance(d, dict):
        raise TypeError("configuration must be an object")
    d = dict(d)
    dpd = d.pop("dp", None)
    return fl.FLConfig(**d, dp=dpmod.DPConfig(**dpd) if dpd is not None else None)


def cfg_to_dict(cfg: fl.FLConfig) -> dict:
    return asdict(cfg)


class HospitalNode:
    """Everything one hospital does, independent of HTTP (so it can be tested directly)."""

    def __init__(self, info: NodeInfo, policy: Policy | None = None, ledger_path: str | pathlib.Path | None = None):
        self._count_lock = threading.Lock()
        self._training_lock = threading.RLock()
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
        self._rounds: dict[str, SimpleNamespace] = {}  # context -> open secure-aggregation round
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
        with self._training_lock:
            try:
                plan = cfg_from_dict(cfg)
            except (TypeError, ValueError) as exc:
                raise PolicyRefusal(self.policy.hospital_id, "training_plan", "invalid configuration") from exc
            self.policy.check_training_budget(plan.dp.epsilon if plan.dp is not None else None)
            if plan.dp is not None:
                for value in (plan.rounds, plan.region_rounds, plan.local_epochs, plan.batch_size):
                    if type(value) is not int or not 0 < value <= sys.maxsize:
                        raise PolicyRefusal(self.policy.hospital_id, "training_plan", "invalid step count")
                if not finite_number(plan.dp.max_grad_norm) or plan.dp.max_grad_norm <= 0:
                    raise PolicyRefusal(self.policy.hospital_id, "training_plan", "invalid clipping norm")
                plan.dp = replace(plan.dp, delta=dpmod.TRAINING_DELTA, noise_multiplier=None)
            # Calibrate on a scratch object so a failed setup cannot partially replace a plan.
            scratch = SimpleNamespace(n=self.node.n)
            try:
                fl._setup_dp([scratch], plan)
            except (ValueError, ArithmeticError) as exc:
                raise PolicyRefusal(self.policy.hospital_id, "training_plan", "cannot calibrate noise") from exc
            self.node.sigma, self.node.steps = scratch.sigma, 0
            self.cfg = plan

    def _training_history(self):
        if not self.ledger.verify():
            raise PolicyRefusal(self.policy.hospital_id, "ledger", "training history failed verification")
        return [(e["sigma"], e["q"], e["steps"]) for e in self.ledger.entries()
                if e["kind"] == "dp_training" and e["node"] == self.id]

    def epsilon(self) -> float | None:
        with self._training_lock:
            history = self._training_history()
            if not history and (self.cfg is None or self.cfg.dp is None):
                return None
            return dpmod.composed_epsilon(history, dpmod.TRAINING_DELTA)

    def _train(self, args: dict, group_size: int) -> np.ndarray:
        # Serialize setup, projection, training and recording for this hospital process.
        with self._training_lock:
            cfg = self.cfg
            if cfg is None:
                raise HTTPException(409, "call /v1/train/setup first")
            self.policy.check_training(cfg.dp.epsilon if cfg.dp else None, group_size)
            weights = np.asarray(args["weights"], dtype=np.float64)
            if cfg.dp is None:
                seed = fl._seed(cfg.seed, args["round"], args["tau"], self.id)
                updated = fl.local_train(self.node, weights, cfg, round_seed=seed)
            else:
                q = dpmod.sample_rate(self.node.n(), cfg.batch_size)
                steps = cfg.local_epochs * dpmod.steps_per_epoch(self.node.n(), cfg.batch_size)
                sigma = self.node.sigma
                if not math.isfinite(sigma) or sigma <= 0:
                    raise PolicyRefusal(self.policy.hospital_id, "training_plan", "invalid noise")
                history = self._training_history()
                projected = dpmod.composed_epsilon(history + [(sigma, q, steps)], cfg.dp.delta)
                self.policy.check_training_budget(projected)
                # Training gradients and noise are cast to float32 by the local optimizer.
                limits = np.finfo(np.float32)
                if not limits.tiny <= cfg.dp.max_grad_norm * sigma <= limits.max:
                    raise PolicyRefusal(self.policy.hospital_id, "training_plan", "unrepresentable noise scale")
                before = self.node.steps
                updated = fl.local_train(self.node, weights, cfg, round_seed=None)
                # local_train counts every Poisson draw including empty batches.
                if self.node.steps - before != steps:
                    raise PolicyRefusal(self.policy.hospital_id, "training_plan", "unexpected step count")
                self.ledger.append("dp_training", node=self.id, sigma=sigma, q=q, steps=steps,
                                   epsilon=projected, delta=cfg.dp.delta, policy_hash=self.policy.digest)
            return np.append((updated - weights) * self.node.n(), self.node.n())

    def evaluate(self, weights: list[float], model: str) -> dict:
        self.policy.check_output("stats")
        y = self.node.y["test"]
        p = fl.predict(model, np.asarray(weights), self.node.X["test"])
        out = fl.summarize(y, p)
        deaths = int(y.sum())
        if any(0 < c < self.policy.min_cell for c in (deaths, len(y) - deaths)):  # then the patients are fine too
            out["n"] = out["prevalence"] = None  # together they give the deaths and survivors
        self.ledger.append("release", what="evaluation summary on the test split", policy_hash=self.policy.digest)
        return out

    def count(self, q: dict) -> dict:
        try:
            cq = query.CountQuery.from_dict(q)
        except (ValueError, OverflowError):
            raise HTTPException(422, "Invalid patient count measure, grouping or cohort") from None
        # One node process owns this ledger. Serialize budget checks through the charge.
        with self._count_lock:
            budget = CountBudget.from_ledger(self.policy, self.ledger, self.id)
            with duckdb.connect(self.info.db_path, read_only=True) as con:
                out = query.answer(con, cq, self.policy, budget, secrets.SystemRandom())
            self.ledger.append("dp_count", node=self.id, query="stratified_count", spec=cq.to_dict(),
                               epsilon=cq.epsilon, mechanism="discrete Laplace", sensitivity=1,
                               age_band_years=out["age_band_years"], suppressed=out["suppressed_cells"],
                               policy_hash=self.policy.digest)
        return out

    # ---- secure aggregation -------------------------------------------------------------------
    def secagg_key(self, context: str) -> dict:
        if context in self._used:
            raise PolicyRefusal(self.policy.hospital_id, "secagg", f"context {context!r} already used")
        self._used.add(context)
        c = Client(self.id)
        self._rounds[context] = SimpleNamespace(client=c, keys={}, enc={}, peers=[])
        return {"public_key": c.public_key.hex(), "enc_key": c.enc_key.hex()}

    def _round(self, context: str) -> SimpleNamespace:
        if context not in self._rounds:
            raise HTTPException(409, f"no open round for context {context!r}; call key first")
        return self._rounds[context]

    def secagg_shares(self, context: str, keys: dict[str, dict], t: int) -> dict[str, str]:
        st = self._round(context)
        if self.id not in keys:
            raise HTTPException(400, "keys must include this node's own")
        if 2 * t <= len(keys):  # a majority: no story about who dropped can collect both secrets of one node
            raise PolicyRefusal(self.policy.hospital_id, "secagg", f"threshold {t} is not a majority of {len(keys)}")
        st.keys = {k: bytes.fromhex(v["public_key"]) for k, v in keys.items()}
        st.enc = {k: bytes.fromhex(v["enc_key"]) for k, v in keys.items()}
        return st.client.sealed_shares(st.enc, t, context.encode())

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
            return self._train(args, group_size)
        raise HTTPException(400, f"unknown operation {op!r}")

    def secagg_contribute(self, context: str, op: str, shares: dict[str, str], args: dict) -> list[int]:
        st = self._round(context)
        peers = {k: st.keys[k] for k in {*shares, self.id}}  # the members whose shares arrived, and this node
        if len(peers) < self.policy.min_secagg_k:
            raise PolicyRefusal(self.policy.hospital_id, "min_secagg_k",
                                f"aggregation group of {len(peers)} < required {self.policy.min_secagg_k}")
        for sender, sealed in shares.items():
            st.client.receive(sender, st.enc[sender], sealed, context.encode())
        x = self._vector(op, args, len(peers))
        st.peers = sorted(peers)
        masked = st.client.double_masked_input(x, peers, context.encode())
        self.ledger.append("release", what=f"masked {op} vector", context=context, group_size=len(peers),
                           policy_hash=self.policy.digest)
        return [int(v) for v in masked]

    def secagg_reveal(self, context: str, survivors: list[str]) -> dict[str, list[int]]:
        st = self._round(context)
        if len(set(survivors)) < self.policy.min_secagg_k:  # the sum would cover too few hospitals
            raise PolicyRefusal(self.policy.hospital_id, "min_secagg_k",
                                f"sum over {len(set(survivors))} survivors < required {self.policy.min_secagg_k}")
        dropped = [p for p in st.peers if p not in survivors]
        out = st.client.reveal(survivors, dropped)
        del self._rounds[context]
        self.ledger.append("release", what="secure-aggregation shares", context=context,
                           survivors=len(set(survivors)), dropped=dropped, policy_hash=self.policy.digest)
        return {owner: list(share) for owner, share in out.items()}


def create_app(node: HospitalNode, token: str | None = None, *, study: str | None = None) -> FastAPI:
    app = FastAPI(title=f"HarmoniFL node {node.id}")

    if study is not None:
        # One local process. Serialize decisions and API calls to avoid a
        # concurrent refusal between checking approval and releasing results.
        import asyncio
        lock = asyncio.Lock()

        @app.middleware("http")
        async def serialize(request, call_next):
            async with lock:
                return await call_next(request)

    def auth(authorization: str | None, *, require_approval=True):
        if token and authorization != f"Bearer {token}":
            raise HTTPException(401, "missing or wrong bearer token")

        if require_approval and study is not None:
            from .steward import approved
            if not node.ledger.verify():
                raise HTTPException(503, "ledger verification failed")
            if not approved(node.ledger, node.policy, "local", study):
                refusal(PolicyRefusal(node.policy.hospital_id, "study", "Local approval required"))

    def refusal(e: PolicyRefusal):
        node.ledger.append("refusal", **e.to_dict(), policy_hash=node.policy.digest)
        raise HTTPException(403, e.to_dict())

    @app.get(f"/{API}/health")
    def health(authorization: str | None = Header(None)):
        auth(authorization, require_approval=False)
        if not node.ledger.verify():
            raise HTTPException(503, "ledger verification failed")
        return {"ready": True}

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
        try:
            node.setup_training(body.get("cfg"))
        except PolicyRefusal as e:
            refusal(e)
        return {"ok": True}

    @app.get(f"/{API}/train/epsilon")
    def epsilon(authorization: str | None = Header(None)):
        auth(authorization)
        try:
            return {"epsilon": node.epsilon()}
        except PolicyRefusal as e:
            refusal(e)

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
            return node.count(body.get("query"))
        except PolicyRefusal as e:
            refusal(e)

    @app.post(f"/{API}/secagg/{{context}}/key")
    def key(context: str, authorization: str | None = Header(None)):
        auth(authorization)
        try:
            return node.secagg_key(context)
        except PolicyRefusal as e:
            refusal(e)

    @app.post(f"/{API}/secagg/{{context}}/shares")
    def shares(context: str, body: dict, authorization: str | None = Header(None)):
        auth(authorization)
        try:
            return {"shares": node.secagg_shares(context, body["keys"], body["t"])}
        except PolicyRefusal as e:
            refusal(e)

    @app.post(f"/{API}/secagg/{{context}}/contribute")
    def contribute(context: str, body: dict, authorization: str | None = Header(None)):
        auth(authorization)
        try:
            return {"masked": node.secagg_contribute(context, body["op"], body["shares"], body.get("args", {}))}
        except PolicyRefusal as e:
            refusal(e)

    @app.post(f"/{API}/secagg/{{context}}/reveal")
    def reveal(context: str, body: dict, authorization: str | None = Header(None)):
        auth(authorization)
        try:
            return {"shares": node.secagg_reveal(context, body["survivors"])}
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
    if policy_file and not pol_path.is_file():
        raise FileNotFoundError(pol_path)
    pol = Policy.load(pol_path) if pol_path.exists() else Policy(hospital_id=str(hospital_id))
    if pol.hospital_id and pol.hospital_id != str(hospital_id):
        raise ValueError("The configured policy belongs to another hospital")
    return HospitalNode(infos[hospital_id], pol, ledger_path)
