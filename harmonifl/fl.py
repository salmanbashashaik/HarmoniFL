"""Hierarchical federated learning: hospital -> region -> national.

Modes:
  local    each hospital trains alone (E1)
  central  pooled data, the non-private upper bound (E2)
  sequential  one shared model visits hospitals in list order (synthetic holdout experiment)
  flat     FedAvg, every hospital reports to the national coordinator (E3)
  hier     hospitals aggregate within their region, regions within the nation (E4-E7)

Per-tier privacy: with `secagg="regional"` each region runs pairwise-masking SecAgg, so the
regional aggregator sees only masked vectors and the national coordinator only regional sums.
With `dp` set, every hospital runs patient-level DP-SGD locally, so the guarantee does not
depend on any aggregator. Model selection uses federated validation loss at every round,
with the same rule for every arm.
"""
from __future__ import annotations

import json
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from opacus import PrivacyEngine
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.utils.data import DataLoader, TensorDataset

from . import dp as dpmod
from .cohort import FEATURES
from .metrics import reliability_bins, summarize
from .network import NodeInfo
from . import secagg
from .secagg import ThinGroupError, secure_sum

LOG_KEYS = ("creatinine", "bun", "glucose", "wbc", "platelets", "lactate")


def _seed(*parts) -> int:
    """Deterministic across processes (Python's hash() is salted per process)."""
    return zlib.crc32("|".join(map(str, parts)).encode())


@dataclass
class FLConfig:
    mode: str = "hier"                 # local | central | flat | hier | sequential
    model: str = "logreg"              # logreg | mlp
    rounds: int = 30                   # national rounds
    region_rounds: int = 1             # regional rounds per national round (HierFAVG tau_2)
    local_epochs: int = 1
    batch_size: int = 32
    lr: float = 0.1
    secagg: str = "none"               # none | regional | all
    min_k: int = 3                     # minimum hospitals per secure-aggregation group
    thin_policy: str = "merge"         # merge thin regions into a neighbour, or keep them thin
    dp: dpmod.DPConfig | None = None
    select_best: bool = True           # best federated-validation round; False = last round (audits)
    seed: int = 0
    device: str = "cpu"
    track_retention: bool = False   # diagnostics only, final sequential cycle


# ------------------------------------------------------------------------------ nodes
class Node:
    """A hospital: its cohort rows never leave this object except as model updates/statistics."""

    def __init__(self, info: NodeInfo, df: pd.DataFrame, seed: int = 0):
        self.info = info
        self.id = f"h{info.hospital_id:03d}"
        rng = np.random.default_rng(seed + info.hospital_id)
        persons = np.sort(df.person_id.unique())
        rng.shuffle(persons)
        cut = np.array([0.6, 0.8]) * len(persons)
        part = {p: ("train" if i < cut[0] else "val" if i < cut[1] else "test") for i, p in enumerate(persons)}
        df = df.assign(split=df.person_id.map(part))
        self.raw = {s: _transform(df[df.split == s]) for s in ("train", "val", "test")}
        self.y = {s: df.loc[df.split == s, "label"].to_numpy(np.float32) for s in ("train", "val", "test")}
        self.X: dict[str, torch.Tensor] = {}
        self.sigma: float | None = None
        self.steps = 0

    def n(self, split: str = "train") -> int:
        return len(self.y[split])

    def stats_contribution(self) -> np.ndarray:
        x = self.raw["train"]
        ok = ~np.isnan(x)
        return np.concatenate([np.where(ok, x, 0).sum(0), np.where(ok, x ** 2, 0).sum(0), ok.sum(0)])

    def transform(self, split: str, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
        z = np.clip(np.nan_to_num((self.raw[split] - mean) / std, nan=0.0), -6, 6)
        return torch.tensor(z, dtype=torch.float32)

    def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        for s in self.raw:
            self.X[s] = self.transform(s, mean, std)
        if getattr(self, "canary_X", None) is not None:
            self.X["train"] = torch.cat([self.X["train"], torch.tensor(self.canary_X)])

    def add_canaries(self, X: np.ndarray, y: np.ndarray) -> None:
        """Audit only: rows injected in model-input space; excluded from shared statistics."""
        self.canary_X, self.canary_y = X.astype(np.float32), y.astype(np.float32)
        self.y["train"] = np.concatenate([self.y["train"], self.canary_y])

    def subset_train(self, keep: np.ndarray) -> "Node":
        """Copy of this node whose training split keeps only rows where `keep` is True (LiRA)."""
        other = Node.__new__(Node)
        other.__dict__.update(self.__dict__)
        other.raw = {**self.raw, "train": self.raw["train"][keep]}
        other.y = {**self.y, "train": self.y["train"][keep]}
        other.X, other.sigma, other.steps = {}, None, 0
        return other


def _transform(df: pd.DataFrame) -> np.ndarray:
    x = df[FEATURES].astype(float).copy()
    for k in LOG_KEYS:
        for a in ("mean", "min", "max"):
            x[f"{k}_{a}"] = np.log(np.clip(x[f"{k}_{a}"], 1e-3, None))
    return x.to_numpy()


def federated_normalization(nodes: list[Node], groups: dict[str, list[Node]],
                            use_secagg: bool) -> tuple[np.ndarray, np.ndarray]:
    """Means/stds from SecAgg'd per-region sums; the coordinator never sees a hospital's statistics."""
    total = 0
    for gname, members in groups.items():
        contrib = {n.id: n.stats_contribution() for n in members}
        total = total + (secure_sum(contrib, f"norm|{gname}".encode(), min_k=1) if use_secagg
                         else sum(contrib.values()))
    f = len(FEATURES)
    s, ss, c = total[:f], total[f:2 * f], np.maximum(total[2 * f:], 1)
    mean = s / c
    std = np.sqrt(np.maximum(ss / c - mean ** 2, 1e-12))
    std[std < 1e-6] = 1.0
    for n in nodes:
        n.set_normalization(mean, std)
    return mean, std


# ------------------------------------------------------------------------------ models
def make_model(kind: str, d: int) -> nn.Module:
    if kind == "logreg":
        return nn.Sequential(nn.Linear(d, 1))
    if kind == "mlp":
        return nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))
    raise ValueError(kind)


def predict(kind: str, w: np.ndarray, X: torch.Tensor) -> np.ndarray:
    model = make_model(kind, X.shape[1])
    vector_to_parameters(torch.tensor(w, dtype=torch.float32), model.parameters())
    with torch.no_grad():
        return torch.sigmoid(model(X).squeeze(-1)).numpy()


def bce(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def local_train(node: Node, w: np.ndarray, cfg: FLConfig, round_seed: int | None) -> np.ndarray:
    if round_seed is not None:  # None: a hospital node under DP, whose sampling and noise come from the OS
        torch.manual_seed(round_seed)
    model = make_model(cfg.model, node.X["train"].shape[1])
    vector_to_parameters(torch.tensor(w, dtype=torch.float32), model.parameters())
    model.to(cfg.device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
    data = TensorDataset(node.X["train"], torch.tensor(node.y["train"]))
    loss_fn = nn.BCEWithLogitsLoss()
    if cfg.dp is not None:
        engine = PrivacyEngine(accountant="rdp")
        model_t, opt, loader = engine.make_private(
            module=model, optimizer=opt, data_loader=DataLoader(data, batch_size=cfg.batch_size),
            noise_multiplier=node.sigma, max_grad_norm=cfg.dp.max_grad_norm, poisson_sampling=True)
        if round_seed is None:  # Opacus' batches and step, their randomness from the OS instead of torch's generator
            loader = dpmod.OSPoissonLoader(loader)
            opt = dpmod.OSNoiseDPOptimizer(opt.original_optimizer, noise_multiplier=opt.noise_multiplier,
                                           max_grad_norm=opt.max_grad_norm, expected_batch_size=opt.expected_batch_size)
        if getattr(node, "grad_canaries", None) is not None:  # audit only: white-box canaries (audit/onerun.py)
            opt.attach_step_hook(node.grad_canaries)
    else:
        model_t = model
        loader = DataLoader(data, batch_size=cfg.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(round_seed))
    model_t.train()
    for _ in range(cfg.local_epochs):
        for xb, yb in loader:
            node.steps += 1  # counted even for empty Poisson batches: conservative accounting
            if len(xb) == 0:
                continue
            opt.zero_grad()
            loss_fn(model_t(xb.to(cfg.device)).squeeze(-1), yb.to(cfg.device)).backward()
            opt.step()
    return parameters_to_vector(model.parameters()).detach().cpu().numpy().astype(np.float64)


# ------------------------------------------------------------------------------ topology
def make_groups(nodes: list[Node], cfg: FLConfig) -> dict[str, list[Node]]:
    if cfg.mode in ("flat", "central", "sequential"):
        return {"national": list(nodes)}
    if cfg.mode == "local":
        return {n.id: [n] for n in nodes}
    groups: dict[str, list[Node]] = defaultdict(list)
    for n in nodes:
        groups[n.info.region].append(n)
    groups = dict(groups)
    if cfg.thin_policy == "merge":
        groups = secagg.merge_thin_groups(groups, cfg.min_k)
    return groups


# ------------------------------------------------------------------------------ training
@dataclass
class RunResult:
    cfg: FLConfig
    weights: np.ndarray
    best_round: int
    history: list[dict] = field(default_factory=list)
    groups: dict[str, list[str]] = field(default_factory=dict)
    thin_groups: list[str] = field(default_factory=list)
    epsilons: dict[str, float] = field(default_factory=dict)
    bytes_up: dict[str, int] = field(default_factory=dict)
    local_weights: dict[str, np.ndarray] = field(default_factory=dict)  # mode == "local" only
    personal: dict[str, np.ndarray] = field(default_factory=dict)       # per-hospital intercepts, never shared
    norm: tuple[np.ndarray, np.ndarray] | None = None  # shared (mean, std) used for preprocessing
    seconds: float = 0.0


def _aggregate(members: list[Node], vectors: dict[str, np.ndarray], context: bytes, cfg: FLConfig,
               secure: bool) -> np.ndarray:
    if not secure:
        return sum(vectors.values())
    min_k = cfg.min_k if cfg.thin_policy == "merge" else 1
    try:
        return secure_sum(vectors, context, min_k=min_k)
    except ThinGroupError:
        raise RuntimeError(f"group {[m.id for m in members]} is thinner than min_k={cfg.min_k}") from None


def run(nodes: list[Node], cfg: FLConfig) -> RunResult:
    if cfg.mode == "sequential":
        if cfg.secagg != "none" or cfg.dp is not None or cfg.region_rounds != 1:
            raise ValueError("Sequential simulation requires no SecAgg, no DP and one regional round")
        if cfg.rounds < 1 or not nodes or len({n.id for n in nodes}) != len(nodes):
            raise ValueError("Sequential training needs positive rounds and distinct hospitals")
    t0 = time.time()
    groups = make_groups(nodes, cfg)
    if cfg.mode == "local":  # no collaboration at all, not even shared normalisation statistics
        for n in nodes:
            federated_normalization([n], {n.id: [n]}, use_secagg=False)
        norm = None
    else:
        norm = federated_normalization(nodes, groups if cfg.mode == "hier" else {"all": nodes},
                                       cfg.secagg != "none")
    d = nodes[0].X["train"].shape[1]
    torch.manual_seed(cfg.seed)
    w0 = parameters_to_vector(make_model(cfg.model, d).parameters()).detach().numpy().astype(np.float64)
    if cfg.mode == "central":
        res = _run_central(nodes, cfg, w0, t0)
        res.norm = norm
        return res
    if cfg.mode == "local":
        return _run_local(nodes, cfg, w0, t0)

    if cfg.mode == "sequential":
        # Each site starts from the previous site's weights. Match flat FedAvg's
        # per-site shuffle seeds so changing visit order does not change minibatches.
        w, best = w0, (np.inf, 0, w0)
        history = []
        after_visit = {}
        for r in range(cfg.rounds):
            for n in nodes:
                w = local_train(n, w, cfg, round_seed=_seed(cfg.seed, r, 0, n.id))
                if cfg.track_retention and r == cfg.rounds - 1:
                    after_visit[n.id] = bce(n.y["test"], predict(cfg.model, w, n.X["test"]))
            val = _federated_val_loss(nodes, cfg, w)
            history.append({"round": r + 1, "val_loss": val})
            if val < best[0] or not cfg.select_best:
                best = (val, r + 1, w.copy())
        if after_visit:
            history[-1]["loss_change"] = {
                n.id: bce(n.y["test"], predict(cfg.model, w, n.X["test"])) - after_visit[n.id]
                for n in nodes}
        return RunResult(cfg, best[2], best[1], history, {"sequence": [n.id for n in nodes]},
                         norm=norm, seconds=time.time() - t0)

    _setup_dp(nodes, cfg)
    regional_secure = cfg.secagg in ("regional", "all")
    w, best = w0.copy(), (np.inf, 0, w0.copy())
    history, bytes_up = [], {"hospital->region": 0, "region->national": 0}
    for r in range(cfg.rounds):
        regional_sums = {}
        for gname, members in groups.items():
            w_g = w.copy()
            for tau in range(cfg.region_rounds):
                vecs = {}
                for n in members:
                    w_i = local_train(n, w_g, cfg, round_seed=_seed(cfg.seed, r, tau, n.id))
                    vecs[n.id] = np.append((w_i - w_g) * n.n(), n.n())
                s = _aggregate(members, vecs, f"r{r}|t{tau}|{gname}".encode(), cfg, regional_secure)
                bytes_up["hospital->region"] += 8 * (d + 1) * len(members)
                w_g = w_g + s[:-1] / s[-1]
            regional_sums[gname] = np.append(w_g * s[-1], s[-1])
        total = sum(regional_sums.values())  # national tier: sums of regional totals only
        bytes_up["region->national"] += 8 * (d + 1) * len(groups)
        w = total[:-1] / total[-1]
        val = _federated_val_loss(nodes, cfg, w)
        history.append({"round": r + 1, "val_loss": val})
        if val < best[0] or not cfg.select_best:
            best = (val, r + 1, w.copy())
    res = RunResult(cfg, best[2], best[1], history, {g: [m.id for m in ms] for g, ms in groups.items()},
                    [g for g, ms in groups.items() if len(ms) < cfg.min_k], bytes_up=bytes_up)
    res.epsilons = _epsilons(nodes, cfg)
    res.norm = norm
    res.seconds = time.time() - t0
    return res


def _setup_dp(nodes: list[Node], cfg: FLConfig) -> None:
    for n in nodes:
        n.steps = 0
        if cfg.dp is None:
            n.sigma = None
            continue
        q = dpmod.sample_rate(n.n(), cfg.batch_size)
        planned = cfg.rounds * cfg.region_rounds * cfg.local_epochs * dpmod.steps_per_epoch(n.n(), cfg.batch_size)
        n.sigma = dpmod.noise_for_target(cfg.dp, q, planned)


def _epsilons(nodes: list[Node], cfg: FLConfig) -> dict[str, float]:
    if cfg.dp is None:
        return {}
    return {n.id: dpmod.epsilon_spent(n.sigma, dpmod.sample_rate(n.n(), cfg.batch_size), n.steps, cfg.dp.delta)
            for n in nodes}


def _federated_val_loss(nodes: list[Node], cfg: FLConfig, w: np.ndarray) -> float:
    num = sum(bce(n.y["val"], predict(cfg.model, w, n.X["val"])) * n.n("val") for n in nodes)
    return num / sum(n.n("val") for n in nodes)


def _run_central(nodes, cfg, w0, t0) -> RunResult:
    pooled = Node.__new__(Node)
    pooled.id, pooled.info, pooled.sigma, pooled.steps = "pooled", None, None, 0
    pooled.X = {s: torch.cat([n.X[s] for n in nodes]) for s in ("train", "val", "test")}
    pooled.y = {s: np.concatenate([n.y[s] for n in nodes]) for s in ("train", "val", "test")}
    w, best, history = w0.copy(), (np.inf, 0, w0.copy()), []
    for r in range(cfg.rounds):
        w = local_train(pooled, w, cfg, round_seed=_seed(cfg.seed, r))
        val = bce(pooled.y["val"], predict(cfg.model, w, pooled.X["val"]))
        history.append({"round": r + 1, "val_loss": val})
        if val < best[0] or not cfg.select_best:
            best = (val, r + 1, w.copy())
    return RunResult(cfg, best[2], best[1], history, seconds=time.time() - t0)


def _run_local(nodes, cfg, w0, t0) -> RunResult:
    res = RunResult(cfg, w0, 0)
    _setup_dp(nodes, cfg)
    for n in nodes:
        w, best = w0.copy(), (np.inf, 0, w0.copy())
        for r in range(cfg.rounds):
            w = local_train(n, w, cfg, round_seed=_seed(cfg.seed, r, n.id))
            val = bce(n.y["val"], predict(cfg.model, w, n.X["val"]))
            if val < best[0] or not cfg.select_best:
                best = (val, r + 1, w.copy())
        res.local_weights[n.id] = best[2]
    res.epsilons = _epsilons(nodes, cfg)
    res.seconds = time.time() - t0
    return res


# ------------------------------------------------------------------------------ evaluation
def evaluate(nodes: list[Node], res: RunResult, split: str = "test") -> dict:
    per_node, ys, ps = {}, [], []
    for n in nodes:
        w = res.local_weights[n.id] if res.cfg.mode == "local" else res.personal.get(n.id, res.weights)
        p = predict(res.cfg.model, w, n.X[split])
        per_node[n.id] = {**summarize(n.y[split], p), "region": n.info.region}
        ys.append(n.y[split])
        ps.append(p)
    y_all, p_all = np.concatenate(ys), np.concatenate(ps)
    pooled = summarize(y_all, p_all)
    eligible = [m["auroc"] for m in per_node.values() if "auroc" in m and m["n"] * m["prevalence"] >= 5]
    by_region = defaultdict(lambda: ([], []))
    for n, y, p in zip(nodes, ys, ps):
        by_region[n.info.region][0].append(y)
        by_region[n.info.region][1].append(p)
    regions = {r: summarize(np.concatenate(v[0]), np.concatenate(v[1])).get("auroc") for r, v in by_region.items()}
    return {"pooled": pooled, "reliability": reliability_bins(y_all, p_all),
            "worst_hospital_auroc": float(min(eligible)) if eligible else None,
            "per_region_auroc": regions, "per_node": per_node}


# ------------------------------------------------------------------------------ released models
def save_model(path, res: RunResult, meta: dict) -> None:
    """Write a released model: weights + the shared normalisation + provenance (no patient data)."""
    info = {"kind": res.cfg.model, "features": FEATURES, **meta}
    np.savez(path, weights=res.weights, mean=res.norm[0], std=res.norm[1], meta=np.array(json.dumps(info)))


def load_model(path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {"weights": z["weights"], "mean": z["mean"], "std": z["std"], **json.loads(str(z["meta"]))}


def score_frame(model: dict, df: pd.DataFrame) -> np.ndarray:
    """Risk for cohort-shaped rows (FEATURES columns), using the model's own normalisation."""
    z = np.clip(np.nan_to_num((_transform(df) - model["mean"]) / model["std"], nan=0.0), -6, 6)
    return predict(model["kind"], model["weights"], torch.tensor(z, dtype=torch.float32))


# ------------------------------------------------------------------------------ recalibration
def _logits(kind: str, w: np.ndarray, X: torch.Tensor) -> np.ndarray:
    model = make_model(kind, X.shape[1])
    vector_to_parameters(torch.tensor(w, dtype=torch.float32), model.parameters())
    with torch.no_grad():
        return model(X).squeeze(-1).numpy().astype(np.float64)


def federated_recalibrate(nodes: list[Node], res: RunResult, iters: int = 15,
                          slope: bool = False) -> tuple[float, float]:
    """Recalibration p = sigmoid(a * logit + c), fitted by Newton's method on validation data.

    Default is intercept only (a = 1): with few events per split, fitting the slope too chases
    validation noise (we measured test slope falling 0.90 -> 0.74), while the intercept reliably
    fixes calibration-in-the-large. slope=True gives full Platt scaling.
    Each hospital sends 5 numbers per iteration (gradient and Hessian sums), summed with secure
    aggregation inside each group, so no hospital's predictions or labels leave it. Not DP.
    A model that is far off can make a Newton step overshoot into predictions saturated at 0 or 1,
    where the Hessian is almost 0 and the next step is huge; so a step that leaves the bracket of
    intercepts already seen to be too low and too high is replaced by bisection of that bracket.
    """
    groups = make_groups(nodes, res.cfg) if res.cfg.mode != "central" else {"all": nodes}
    a, c = 1.0, 0.0
    lo, hi = -np.inf, np.inf
    for it in range(iters):
        total = np.zeros(5)
        for gname, members in groups.items():
            contrib = {}
            for n in members:
                w = res.local_weights[n.id] if res.cfg.mode == "local" else res.weights
                z, y = _logits(res.cfg.model, w, n.X["val"]), n.y["val"]
                p = 1 / (1 + np.exp(-(a * z + c)))
                r, v = p - y, p * (1 - p)
                contrib[n.id] = np.array([(r * z).sum(), r.sum(), (v * z * z).sum(), (v * z).sum(), v.sum()])
            secure = res.cfg.secagg != "none" and len(members) > 1
            total += secure_sum(contrib, f"recal|{it}|{gname}".encode(), min_k=1) if secure else sum(contrib.values())
        if slope:
            H = np.array([[total[2], total[3]], [total[3], total[4]]]) + 1e-6 * np.eye(2)
            step = np.linalg.solve(H, total[:2])
            a, c = a - step[0], c - step[1]
        else:
            if total[1] < 0:  # fewer predicted than observed deaths: the intercept must rise
                lo = c
            else:
                hi = c
            newton = c - total[1] / (total[4] + 1e-6)
            c = newton if lo <= newton <= hi else (lo + hi) / 2
    return float(a), float(c)


def fold_recalibration(kind: str, w: np.ndarray, a: float, c: float) -> np.ndarray:
    """Fold (a, c) into the last Linear layer, so the released model needs no extra step."""
    w = w.copy()
    n_last = 65 if kind == "mlp" else len(w)  # mlp: 64 weights + bias; logreg: all weights + bias
    w[-n_last:-1] *= a
    w[-1] = a * w[-1] + c
    return w


def local_intercepts(nodes: list[Node], res: RunResult, ridge: float = 1.0, iters: int = 20) -> dict[str, np.ndarray]:
    """Each hospital shifts the shared model's intercept to its own baseline risk.

    Fitted on the hospital's own validation patients with a ridge penalty (a N(0, 1) prior on the
    shift, so a small hospital with few deaths is pulled toward the shared model). Nothing leaves
    the hospital: the personalised model is only ever used there.
    """
    out = {}
    for n in nodes:
        z, y = _logits(res.cfg.model, res.weights, n.X["val"]), n.y["val"]
        c = 0.0
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(z + c)))
            c -= ((p - y).sum() + ridge * c) / ((p * (1 - p)).sum() + ridge)
        out[n.id] = fold_recalibration(res.cfg.model, res.weights, 1.0, c)
    return out
