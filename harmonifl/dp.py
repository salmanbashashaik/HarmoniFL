"""Patient-level DP-SGD inside each hospital (Opacus) and its accounting.

The unit of privacy is the patient: the cohort keeps one ICU stay per patient, so Opacus'
per-example clipping and noise is per-patient. (With `first_stay_only=False` it is only
record-level; a patient with k stays then gets a weaker, group-privacy guarantee.)
Accounting uses the RDP accountant over (noise multiplier, Poisson sampling rate, steps).
"""
from __future__ import annotations

import math
import secrets
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
from opacus.optimizers import DPOptimizer
from opacus.optimizers.optimizer import _check_processed_flag, _mark_as_processed


TRAINING_DELTA = 1e-5


@dataclass(frozen=True)
class DPConfig:
    epsilon: float = 3.0           # target, per hospital, for the whole training run
    delta: float = TRAINING_DELTA
    max_grad_norm: float = 1.0
    noise_multiplier: float | None = None  # set to force sigma (e.g. 0.0 for the no-noise audit test)


def steps_per_epoch(n: int, batch_size: int) -> int:
    return math.ceil(n / batch_size)


def sample_rate(n: int, batch_size: int) -> float:
    """Opacus' Poisson rate when wrapping a DataLoader: 1 / len(data_loader)."""
    return 1.0 / steps_per_epoch(n, batch_size)


def noise_for_target(cfg: DPConfig, q: float, steps: int) -> float:
    if cfg.noise_multiplier is not None:
        return cfg.noise_multiplier
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(get_noise_multiplier(target_epsilon=cfg.epsilon, target_delta=cfg.delta,
                                          sample_rate=q, steps=steps, accountant="rdp"))


def epsilon_spent(sigma: float, q: float, steps: int, delta: float) -> float:
    if steps == 0:
        return 0.0
    if sigma == 0:
        return float("inf")
    return composed_epsilon([(sigma, q, steps)], delta)


def composed_epsilon(history: list[tuple[float, float, int]], delta: float) -> float:
    """Compose actual mechanisms at a single delta, even if setups change sampling or noise."""
    if not history:
        return 0.0
    acc = RDPAccountant()
    for sigma, q, steps in history:
        if acc.history and acc.history[-1][:2] == (sigma, q):
            steps += acc.history.pop()[2]
        acc.history.append((sigma, q, steps))
    return float(acc.get_epsilon(delta))


class OSPoissonLoader:
    """The batches of Opacus' Poisson-sampling `loader`, drawn from the operating system's cryptographic generator
    instead of torch's: as many per epoch, and each patient in each batch independently with probability
    floor(q * 2**64) / 2**64, which is at most Opacus' rate q, the one the accounting uses, and less by under 2**-64."""

    def __init__(self, loader):
        self.X, self.y = loader.dataset.tensors
        self.steps, self.below = len(loader), np.uint64(int(loader.sample_rate * 2.0 ** 64) - 1)

    def __iter__(self):
        for _ in range(self.steps):
            draws = np.frombuffer(secrets.token_bytes(8 * len(self.X)), np.uint64)  # one 64-bit draw per patient
            idx = torch.from_numpy(np.flatnonzero(draws <= self.below))
            yield self.X[idx], self.y[idx]


def os_gaussian(std: float, reference: torch.Tensor) -> torch.Tensor:
    """Gaussian noise N(0, std**2) shaped like `reference`, from the operating system's cryptographic generator, and
    hardened against floating-point attacks as Opacus' `secure_mode` is (Holohan and Braghin 2021): each value is
    the sum of four Box-Muller samples, halved."""
    n = reference.numel()
    u = (np.frombuffer(secrets.token_bytes(32 * n), np.uint64) >> np.uint64(11)) * 2.0 ** -53  # 4n uniforms in [0, 1)
    r, theta = np.sqrt(-2 * np.log(1 - u[:2 * n])), 2 * np.pi * u[2 * n:]
    z = np.concatenate([r * np.cos(theta), r * np.sin(theta)])  # 4n independent standard normals
    return torch.from_numpy(std * z.reshape(4, n).sum(0) / 2).to(reference.dtype).reshape(reference.shape)


class OSNoiseDPOptimizer(DPOptimizer):
    """Opacus' DP-SGD step (clip, sum, add noise, scale), with its noise from `os_gaussian` instead of torch's
    generator: Opacus' own `secure_mode` would do the same, but needs `torchcsprng`, which isn't installed."""

    def add_noise(self):
        for p in self.params:
            _check_processed_flag(p.summed_grad)
            noise = os_gaussian(self.noise_multiplier * self.max_grad_norm, p.summed_grad)
            p.grad = (p.summed_grad + noise).view_as(p)
            _mark_as_processed(p.summed_grad)
