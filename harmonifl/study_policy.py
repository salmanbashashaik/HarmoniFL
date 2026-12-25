"""Local rules for the synthetic distributed study. No arbitrary queries."""
from __future__ import annotations

from pathlib import Path
import secrets
from typing import Literal

import duckdb
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from . import cohort, dq, fl
from .analytics import dp_count
from .ledger import Ledger
from .metrics import summarize
from .network import NodeInfo
from .vocab import Vocabulary

STUDY = "icu-mortality-24h"


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
    hospital: int = Field(gt=0)
    study: str
    train: bool
    export_weights: bool
    evaluate: bool
    feasibility: Literal["deny", "eligible", "noisy_count"]
    minimum: int = Field(ge=11)
    count_budget: float = Field(ge=0, le=1)
    max_updates: int = Field(ge=0, le=1000)


def consented_frame(con, vocab):
    """A missing, negative or different-purpose decision never counts as consent."""
    allowed = con.execute("""
        SELECT person_id FROM study_consent WHERE purpose = ? AND granted IS TRUE
        ORDER BY person_id""", [STUDY]).df()
    frame = cohort.build(con, vocab)
    return frame[frame.person_id.isin(allowed.person_id)]


class LocalStudy:
    """One process owns one database, one validated policy and one release ledger."""

    def __init__(self, info: NodeInfo, device: str = "cpu"):
        home = Path(info.db_path).parent
        self.policy = Policy.model_validate_json((home / "policy.json").read_text())
        if info.hospital_id != self.policy.hospital or self.policy.study != STUDY:
            raise ValueError("Policy does not match this hospital and study")
        self.log = Ledger(home / "releases.jsonl")
        if not self.log.verify():
            raise ValueError("Local release ledger failed verification")
        self.device = device
        vocab = Vocabulary()
        with duckdb.connect(info.db_path, read_only=True) as con:
            self.quality = dq.gate(dq.local_checks(con, vocab))["passed"]
            self.node = fl.Node(info, consented_frame(con, vocab))
        self.ready = False

    def _allow(self, action):
        p = self.policy
        if not self.quality:
            return False
        if action == "fit":
            return (p.train and p.export_weights and self.node.n() >= p.minimum and
                    sum(e["kind"] == "fit" for e in self.log.entries()) < p.max_updates)
        if action == "score":
            size = self.node.n("test") if p.train else sum(map(len, self.node.y.values()))
            return p.evaluate and size >= p.minimum
        if action == "query":
            return p.feasibility != "deny"
        return False

    def _query(self):
        p = self.policy
        n = sum(len(y) for y in self.node.y.values())
        if p.feasibility == "eligible":
            return {"eligible": n >= p.minimum}
        cost = 0.1
        spent = sum(e.get("epsilon", 0) for e in self.log.entries() if e["kind"] == "dp_count")
        if spent + cost > p.count_budget + 1e-12:
            return {"blocked": True}
        self.log.append("dp_count", node=self.node.id, query=STUDY, epsilon=cost)
        # Threshold the noisy count. A suppressed response also consumes budget.
        return {"noisy_count": dp_count(n, cost, secrets.SystemRandom(), p.minimum)}

    def handle(self, req):
        action = req.get("action")
        if req.get("study") != STUDY:
            return {"blocked": True}
        if action == "start" and not self.ready:
            mean, std = _vector(req["mean"]), _vector(req["std"])
            if np.any(std <= 0):
                raise ValueError("Invalid scale")
            self.node.set_normalization(mean, std)
            self.ready = True
            reply = {"quality": self.quality, "train": self._allow("fit"), "score": self._allow("score")}
        elif not self.ready or not self._allow(action):
            self.log.append("denied", operation=action if action in ("fit", "score", "query") else "invalid")
            return {"blocked": True}
        elif action == "query":
            reply = self._query()
        else:
            w = _vector(req["weights"], 1)
            if action == "fit":
                cfg = fl.FLConfig(mode="sequential", rounds=1, lr=0.05, device=self.device)
                w = fl.local_train(self.node, w, cfg, fl._seed(req["round"], self.node.id))
                reply = {"weights": w.tolist()}
            else:
                splits = ["test"] if self.policy.train else ["train", "val", "test"]
                y = np.concatenate([self.node.y[k] for k in splits])
                predictions = np.concatenate([fl.predict("logreg", w, self.node.X[k]) for k in splits])
                metrics = summarize(y, predictions)
                reply = {k: metrics.get(k) for k in ("auroc", "brier")}
        self.log.append(action, fields=sorted(reply))
        return reply


def _vector(values, extra=0):
    v = np.asarray(values, dtype=float)
    if v.shape != (len(cohort.FEATURES) + extra,) or not np.isfinite(v).all():
        raise ValueError("Invalid model or normalization vector")
    return v
