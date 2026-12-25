"""Privacy auditing with one training run (Steinke, Nasr & Jagielski, NeurIPS 2023).

Insert m canaries into one hospital, each independently included with probability 1/2. Train
once. Guess membership for the canaries the model is most / least confident about; the
number of correct guesses gives a statistical *lower bound* on epsilon.

If the lower bound exceeds the claimed epsilon, the DP implementation is broken. Running it
with noise switched off must give a large lower bound; otherwise the auditor itself is too
weak to catch anything (the no-noise regression test).

The bound is for (epsilon, delta)-DP, the guarantee DP-SGD claims (the paper's Corollary 5.4):
with delta > 0 a mechanism may give more correct guesses than the pure-DP binomial allows.

`run` puts the canaries in the input and scores them on the final model, the paper's weakest
setting. `run_white_box` puts them in the gradients (the paper's Dirac canaries), which gives
bounds tight enough to catch a hospital node that adds a quarter of the noise it claims.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import binom
from torch.nn.utils import parameters_to_vector

from .. import dp as dpmod
from .. import fl


def p_value(correct: int, guesses: int, canaries: int, eps: float, delta: float) -> float:
    """Upper bound on P[at least `correct` right] if the mechanism is (eps, delta)-DP.

    f(v) = P[Binomial(guesses, e^eps / (1 + e^eps)) >= v], plus
    2 * canaries * delta * max over i in 1..canaries of (f(correct - i) - f(correct)) / i.
    f is 1 for v <= 0, so the terms with i > correct are smaller than the one at i = correct.
    """
    f = binom.sf(correct - 1 - np.arange(correct + 1), guesses, 1 / (1 + np.exp(-eps)))  # f(correct - i)
    if delta == 0 or correct == 0:
        return float(f[0])
    return float(f[0] + 2 * canaries * delta * np.max((f[1:] - f[0]) / np.arange(1, correct + 1)))


def eps_lower_bound(correct: int, guesses: int, canaries: int = 0, delta: float = 0.0,
                    beta: float = 0.05) -> float:
    """Largest eps that the observed number of correct guesses rejects at confidence 1-beta."""
    def p(eps: float) -> float:
        return p_value(correct, guesses, canaries, eps, delta)
    if guesses == 0 or p(0.0) > beta:
        return 0.0
    lo, hi = 0.0, 50.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p(mid) <= beta else (lo, mid)
    return lo


def make_canaries(m: int, d: int, rng: np.random.Generator, magnitude: float = 1.0):
    """Random +/-magnitude in every feature (z-scores, so about a patient's scale), all labelled
    with the rare class (death), so an unseen canary gets a low score and a memorised one stands
    out. Canaries of +/-4 were further from the patients and memorised less (docs/09)."""
    return rng.choice([-magnitude, magnitude], (m, d)), np.ones(m)


def run(nodes: list[fl.Node], cfg: fl.FLConfig, m: int = 250, guesses: int = 100, seed: int = 0) -> dict:
    """Audit the DP-SGD mechanism where the guarantee lives: inside one hospital.

    The audited release is the hospital's own trained model (cfg.mode should be "local"); the
    federated global model is a post-processing of such releases, so it can only leak less.
    """
    rng = np.random.default_rng(seed)
    target = max(nodes, key=lambda n: n.n())
    d = target.raw["train"].shape[1]
    X, y = make_canaries(m, d, rng)
    included = rng.random(m) < 0.5
    y_train = target.y["train"]
    target.add_canaries(X[included], y[included])
    try:
        res = fl.run([target], cfg)
    finally:
        target.canary_X, target.y["train"] = None, y_train
    w = res.local_weights[target.id] if cfg.mode == "local" else res.weights
    model = fl.make_model(cfg.model, d)
    torch.nn.utils.vector_to_parameters(torch.tensor(w, dtype=torch.float32), model.parameters())
    with torch.no_grad():  # raw logit: probabilities saturate and would tie at the clip value
        score = model(torch.tensor(X, dtype=torch.float32)).squeeze(-1).numpy()
    order = np.argsort(score)
    half = guesses // 2
    correct = int(included[order[-half:]].sum() + (~included[order[:half]]).sum())
    claimed = res.epsilons.get(target.id, float("inf"))
    delta = cfg.dp.delta if cfg.dp is not None else 0.0
    lb = eps_lower_bound(correct, 2 * half, m, delta)
    return {"target_node": target.id, "canaries": m, "guesses": 2 * half, "correct": correct,
            "delta": delta, "eps_lower_bound": round(lb, 3), "claimed_epsilon": claimed,
            "violation": bool(lb > claimed)}


class GradientCanaries:
    """Audit only: Dirac gradient canaries, canary i in its own input column d + i, which every patient has at 0,
    so no patient's gradient touches that coordinate of the first layer's weight and the model's predictions don't
    depend on it. At every DP-SGD step each canary in the run joins with the sampling rate q the accountant assumes
    and adds the clipping norm to its coordinate, as a patient whose clipped gradient points there would; the
    optimizer's own noise covers that coordinate as it covers every other one."""

    def __init__(self, included: np.ndarray, d: int, q: float, norm: float, rng: np.random.Generator):
        self.included, self.d, self.q, self.norm, self.rng = included, d, q, norm, rng

    def __call__(self, opt) -> None:  # Opacus step hook: after the noise and the scaling by the expected batch size
        joined = self.included & (self.rng.random(len(self.included)) < self.q)
        weight = opt.params[0]  # the first layer's weight; row 0 holds the canaries' coordinates
        push = torch.from_numpy(joined * self.norm).to(weight.grad.dtype)
        weight.grad[0, self.d:] += push / (opt.expected_batch_size * opt.accumulated_iterations)  # scaled like the noise


def run_white_box(nodes: list[fl.Node], cfg: fl.FLConfig, m: int = 5000, guesses: int = 500, seed: int = 0) -> dict:
    """White-box audit of the largest hospital's local DP-SGD, trained as a hospital node trains it (sampling and
    noise from the operating system), with m gradient canaries, each in the run with probability 1/2. A canary's
    score is how far its coordinate moved; the last model is the release. Needs cfg.dp (noise_multiplier=0.0 for
    the no-noise power test)."""
    rng = np.random.default_rng(seed)
    target = max(nodes, key=lambda n: n.n())
    fl.federated_normalization([target], {target.id: [target]}, use_secagg=False)  # its own statistics, as "local"
    d, unpadded = target.X["train"].shape[1], dict(target.X)
    target.X = {s: torch.cat([x, torch.zeros(len(x), m)], 1) for s, x in unpadded.items()}
    included = rng.random(m) < 0.5
    fl._setup_dp([target], cfg)
    target.grad_canaries = GradientCanaries(included, d, dpmod.sample_rate(target.n(), cfg.batch_size),
                                            cfg.dp.max_grad_norm, rng)
    torch.manual_seed(cfg.seed)
    w0 = parameters_to_vector(fl.make_model(cfg.model, d + m).parameters()).detach().numpy().astype(np.float64)
    w = w0
    try:
        for _ in range(cfg.rounds):
            w = fl.local_train(target, w, cfg, round_seed=None)
    finally:
        target.grad_canaries, target.X = None, unpadded
    score = (w0 - w)[d:d + m]  # row 0 of the first layer's weight comes first in the parameter vector
    order = np.argsort(score)
    half = guesses // 2
    correct = int(included[order[-half:]].sum() + (~included[order[:half]]).sum())
    claimed = fl._epsilons([target], cfg)[target.id]
    lb = eps_lower_bound(correct, 2 * half, m, cfg.dp.delta)
    return {"target_node": target.id, "canaries": m, "guesses": 2 * half, "correct": correct,
            "delta": cfg.dp.delta, "eps_lower_bound": round(lb, 3), "claimed_epsilon": claimed,
            "violation": bool(lb > claimed)}
