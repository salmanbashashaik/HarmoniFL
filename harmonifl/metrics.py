"""Discrimination and calibration metrics for a binary risk model."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def calibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Calibration intercept and slope from a logistic fit of y on logit(p)."""
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    fit = LogisticRegression(C=1e6).fit(logit.reshape(-1, 1), y)
    return float(fit.intercept_[0]), float(fit.coef_[0, 0])


def calibration_in_the_large(y: np.ndarray, p: np.ndarray, iters: int = 50) -> float:
    """Intercept a of logit P(y=1) = a + logit(p) (slope fixed at 1). 0 is ideal; a > 0 means
    predicted risks are too low on average, a < 0 too high."""
    offset = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    a = 0.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(a + offset)))
        grad, hess = float(np.sum(y - q)), float(np.sum(q * (1 - q)))
        if hess <= 0:
            break
        step = grad / hess
        a += step
        if abs(step) < 1e-10:
            break
    return float(a)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def summarize(y: np.ndarray, p: np.ndarray) -> dict:
    out = {"n": int(len(y)), "prevalence": float(y.mean()) if len(y) else float("nan")}
    if len(np.unique(y)) < 2:
        return out
    out.update(auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)),
               brier=float(brier_score_loss(y, p)), ece=ece(y, p))
    out["cal_intercept"], out["cal_slope"] = calibration(y, p)
    out["cal_in_the_large"] = calibration_in_the_large(y, p)
    return out
