"""Per-hospital policy: each hospital states, in a file it controls, what may leave it.

This is the "express policy" layer. A policy is a small JSON file next to the hospital's OMOP
database. The node enforces its own policy; the coordinator only ever *reads* policies (via
their hashes in the ledger) and adapts the study to the strictest one where a network-wide
setting is needed (smallest releasable count, secure-aggregation group size).

Refusals are explicit: a request that breaks a policy raises `PolicyRefusal` with the rule and
the reason, and the caller records it in the ledger. Nothing is silently dropped.

Policy v0 fields (all optional; defaults are the project's current hard-coded behaviour):

    participate              bool   take part in studies at all
    min_cell                 int    smallest count that may be released (CMS rule: 11)
    count_epsilon_budget     float  total epsilon this hospital spends on count queries
    require_dp_training      bool   refuse training runs without differential privacy
    max_training_epsilon     float  network training budget across setups (null = no cap)
    min_secagg_k             int    smallest secure-aggregation group this hospital joins
    min_age_band_years       int    narrowest age band a query answer may use (1 = exact ages)
    allowed_outputs          list   kinds of release allowed: dq_summary, counts,
                                    diagnosis_counts, stats, masked_updates, model

A count that uses a diagnosis needs both `counts` and `diagnosis_counts`. A policy file written before
`diagnosis_counts` existed doesn't list it, so that hospital refuses such counts until it adds it.
"""
from __future__ import annotations

import hashlib
import math
import json
import pathlib
import sys
from dataclasses import asdict, dataclass, field, fields

OUTPUT_KINDS = ("dq_summary", "counts", "diagnosis_counts", "stats", "masked_updates", "model")


def finite_number(value: object) -> bool:
    """Compare before converting. math.isfinite can overflow on unbounded JSON integers."""
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


class PolicyRefusal(Exception):
    def __init__(self, hospital: str, rule: str, reason: str):
        super().__init__(f"hospital {hospital} refuses ({rule}): {reason}")
        self.hospital, self.rule, self.reason = hospital, rule, reason

    def to_dict(self) -> dict:
        return {"hospital": self.hospital, "rule": self.rule, "reason": self.reason}


@dataclass(frozen=True)
class Policy:
    hospital_id: str = ""
    participate: bool = True
    min_cell: int = 11
    count_epsilon_budget: float = 1.0
    require_dp_training: bool = False
    max_training_epsilon: float | None = None
    min_secagg_k: int = 3
    min_age_band_years: int = 5
    allowed_outputs: tuple[str, ...] = field(default=OUTPUT_KINDS)

    def __post_init__(self):
        object.__setattr__(self, "allowed_outputs", tuple(self.allowed_outputs))
        if not isinstance(self.hospital_id, str):
            raise ValueError("hospital_id must be text")
        if type(self.participate) is not bool or type(self.require_dp_training) is not bool:
            raise ValueError("Participation and DP settings must be booleans")
        for value in (self.min_cell, self.min_secagg_k, self.min_age_band_years):
            if type(value) is not int:
                raise ValueError("Policy thresholds must be integers")
        for value in (self.count_epsilon_budget, self.max_training_epsilon):
            if value is not None and not finite_number(value):
                raise ValueError("Policy budgets must be finite numbers")
        if self.count_epsilon_budget is None:
            raise ValueError("Missing count budget")
        errors = []
        if self.min_cell < 1:
            errors.append("min_cell must be >= 1")
        if self.count_epsilon_budget < 0:
            errors.append("count_epsilon_budget must be >= 0")
        if self.max_training_epsilon is not None and self.max_training_epsilon <= 0:
            errors.append("max_training_epsilon must be > 0 or null")
        if self.min_secagg_k < 1:
            errors.append("min_secagg_k must be >= 1")
        if self.min_age_band_years < 1:
            errors.append("min_age_band_years must be >= 1")
        unknown = set(self.allowed_outputs) - set(OUTPUT_KINDS)
        if unknown:
            errors.append(f"unknown allowed_outputs {sorted(unknown)}; choose from {list(OUTPUT_KINDS)}")
        if errors:
            raise ValueError(f"invalid policy for hospital {self.hospital_id or '?'}: " + "; ".join(errors))

    # ---- serialisation ------------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        d["allowed_outputs"] = list(self.allowed_outputs)
        return d

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical JSON: what the ledger records as 'the rules in force'."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_dict(cls, d: dict) -> "Policy":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown policy fields {sorted(unknown)}; known: {sorted(known)}")
        return cls(**d)

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "Policy":
        return cls.from_dict(json.loads(pathlib.Path(path).read_text()))

    def save(self, path: str | pathlib.Path) -> None:
        pathlib.Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    # ---- enforcement --------------------------------------------------------------------------
    def check_output(self, kind: str) -> None:
        if not self.participate:
            raise PolicyRefusal(self.hospital_id, "participate", "hospital does not take part in studies")
        if kind not in self.allowed_outputs:
            raise PolicyRefusal(self.hospital_id, "allowed_outputs", f"release of '{kind}' is not allowed")

    def check_training_budget(self, epsilon: float | None) -> None:
        """Check either the declared target or a locally composed privacy bound."""
        if epsilon is not None and (not finite_number(epsilon) or epsilon <= 0):
            raise PolicyRefusal(self.hospital_id, "max_training_epsilon", "invalid training epsilon")
        if (self.require_dp_training or self.max_training_epsilon is not None) and epsilon is None:
            raise PolicyRefusal(self.hospital_id, "require_dp_training", "training without differential privacy")
        if epsilon is not None and self.max_training_epsilon is not None and epsilon > self.max_training_epsilon:
            raise PolicyRefusal(self.hospital_id, "max_training_epsilon",
                                f"epsilon {epsilon:g} > allowed {self.max_training_epsilon:g}")

    def check_training(self, epsilon: float | None, group_size: int) -> None:
        """epsilon: the run's per-hospital target (None = no DP); group_size: hospitals in its
        secure-aggregation group (1 for local-only training)."""
        self.check_output("masked_updates")
        self.check_training_budget(epsilon)
        if group_size < self.min_secagg_k:
            raise PolicyRefusal(self.hospital_id, "min_secagg_k",
                                f"aggregation group of {group_size} < required {self.min_secagg_k}")


class CountBudget:
    """Tracks one hospital's epsilon spent on count queries against its policy budget."""

    def __init__(self, policy: Policy, spent: float = 0.0):
        self.policy, self.spent = policy, spent

    @classmethod
    def from_ledger(cls, policy: Policy, ledger, node: str) -> "CountBudget":
        """The budget must survive restarts: start from every count already charged to `node`."""
        if not ledger.verify():
            raise ValueError("Cannot reconstruct count budget from an invalid ledger")
        from .ledger import count_node

        spent = 0.0
        for e in ledger.entries():
            if e["kind"] == "dp_count" and count_node(e["node"]) == count_node(node):
                cost = e.get("epsilon")
                if type(cost) not in (int, float) or not math.isfinite(cost) or cost <= 0:
                    raise ValueError("Invalid count ledger charge")
                spent += cost
        return cls(policy, spent)

    def spend(self, epsilon: float) -> None:
        if not finite_number(epsilon) or epsilon <= 0:
            raise ValueError("Invalid epsilon")
        self.policy.check_output("counts")
        if self.spent + epsilon > self.policy.count_epsilon_budget + 1e-12:
            raise PolicyRefusal(self.policy.hospital_id, "count_epsilon_budget",
                                f"spent {self.spent:g} + {epsilon:g} > budget {self.policy.count_epsilon_budget:g}")
        self.spent += epsilon


def network_settings(policies: list[Policy]) -> dict:
    """Network-wide values that must satisfy every hospital: the strictest one wins."""
    active = [p for p in policies if p.participate] or [Policy()]
    return {"min_cell": max(p.min_cell for p in active),
            "min_k": max(p.min_secagg_k for p in active),
            "min_age_band_years": max(p.min_age_band_years for p in active)}


def load_policies(directory: str | pathlib.Path, hospital_ids: list) -> dict[str, Policy]:
    """`<directory>/<hospital_id>.json` per hospital; hospitals without a file get the defaults."""
    directory = pathlib.Path(directory)
    out = {}
    for hid in hospital_ids:
        f = directory / f"{hid}.json"
        p = Policy.load(f) if f.exists() else Policy()
        if p.hospital_id and p.hospital_id != str(hid):
            raise ValueError(f"Policy for another hospital in {f.name}")
        out[str(hid)] = p if p.hospital_id else Policy.from_dict({**p.to_dict(), "hospital_id": str(hid)})
    return out


def write_defaults(directory: str | pathlib.Path, hospital_ids: list, overwrite: bool = False) -> list[pathlib.Path]:
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for hid in hospital_ids:
        f = directory / f"{hid}.json"
        if overwrite or not f.exists():
            Policy(hospital_id=str(hid)).save(f)
            written.append(f)
    return written


def eligible(policies: dict[str, Policy], hospital_ids: list, epsilon: float | None,
             group_of: dict[str, int]) -> tuple[list, list[dict]]:
    """Which hospitals accept this training run. Returns (kept ids, refusals)."""
    kept, refusals = [], []
    for hid in hospital_ids:
        try:
            policies[str(hid)].check_training(epsilon, group_of.get(str(hid), 1))
            kept.append(hid)
        except PolicyRefusal as r:
            refusals.append(r.to_dict())
    return kept, refusals
