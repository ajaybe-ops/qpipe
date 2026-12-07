"""Chinchilla-style data-scaling fits and effective-token accounting.

Model: L(D) = E + B * D^(-beta), fitted by profiling over beta (linear least
squares in E,B for each beta). We deliberately fit *loss vs tokens* with the model
size held fixed: that is the slice of the scaling law a data pipeline can move.

Effective tokens: the number of tokens on the clean curve required to reach the
loss actually achieved by a dirty run. gain = D_eff / D_dirty.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class LossFit:
    E: float
    B: float
    beta: float
    r2: float
    sse: float

    def predict(self, d: np.ndarray | float) -> np.ndarray:
        d = np.asarray(d, dtype=np.float64)
        return self.E + self.B * np.power(d, -self.beta)

    def as_dict(self) -> dict[str, float]:
        return {"E": self.E, "B": self.B, "beta": self.beta, "r2": self.r2, "sse": self.sse}


def fit_loss_curve(tokens: Sequence[float], losses: Sequence[float], n_grid: int = 600) -> LossFit:
    d = np.asarray(tokens, dtype=np.float64)
    y = np.asarray(losses, dtype=np.float64)
    if d.size < 3:
        raise ValueError("need >= 3 points to fit E, B, beta")
    if np.any(d <= 0):
        raise ValueError("tokens must be positive")
    best: LossFit | None = None
    for beta in np.geomspace(1e-3, 2.0, n_grid):
        X = np.column_stack([np.ones_like(d), np.power(d, -beta)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        E, B = float(coef[0]), float(coef[1])
        if B <= 0 or E <= 0:
            continue
        pred = X @ coef
        sse = float(np.sum((pred - y) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - sse / ss_tot if ss_tot > 0 else 1.0
        if best is None or sse < best.sse:
            best = LossFit(E=E, B=B, beta=float(beta), r2=r2, sse=sse)
    if best is None:
        raise RuntimeError("no valid scaling fit (E,B > 0)")
    return best


def effective_tokens(target_loss: float, fit: LossFit) -> float:
    """Tokens on `fit`'s curve needed to reach target_loss."""
    if target_loss <= fit.E:
        return float("inf")
    return float(((target_loss - fit.E) / fit.B) ** (-1.0 / fit.beta))


def effective_gain(dirty_loss: float, dirty_tokens: float, clean_fit: LossFit) -> dict[str, float]:
    """How many clean tokens the dirty run's loss is worth at the same budget."""
    d_eff = effective_tokens(dirty_loss, clean_fit)
    return {
        "dirty_tokens": dirty_tokens,
        "dirty_loss": dirty_loss,
        "clean_equivalent_tokens": d_eff,
        "effective_token_gain": d_eff / dirty_tokens if dirty_tokens else float("nan"),
        "loss_improvement": dirty_loss - clean_fit.predict(dirty_tokens),
    }


def bootstrap_gain(
    tokens: Sequence[float],
    losses: Sequence[float],
    dirty_loss: float,
    dirty_tokens: float,
    n_boot: int = 200,
    seed: int = 0,
) -> dict[str, float]:
    """Residual bootstrap over the measured points; reports 5-95% gain interval."""
    d = np.asarray(tokens, dtype=np.float64)
    y = np.asarray(losses, dtype=np.float64)
    fit = fit_loss_curve(d, y)
    resid = y - fit.predict(d)
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(n_boot):
        yb = fit.predict(d) + rng.choice(resid, size=resid.size, replace=True)
        try:
            fb = fit_loss_curve(d, yb, n_grid=200)
            g = effective_gain(dirty_loss, dirty_tokens, fb)["effective_token_gain"]
            if math.isfinite(g):
                gains.append(g)
        except RuntimeError:
            continue
    lo, hi = np.percentile(gains, [5, 95]) if gains else (float("nan"), float("nan"))
    return {"gain_mean": float(np.mean(gains)) if gains else float("nan"), "gain_p05": float(lo), "gain_p95": float(hi)}


def chinchilla_tokens(params: float, ratio: float = 20.0) -> float:
    """Compute-optimal token budget (Chinchilla: ~20 tokens/param)."""
    return params * ratio


def projected_loss(
    params: float, tokens: float, E: float = 1.69, A: float = 406.4, B: float = 410.7,
    alpha: float = 0.34, beta: float = 0.28,
) -> float:
    """Chinchilla parametric form, for the *projection* row only (not measured here).

    Constants are the published Chinchilla fit (Hoffmann et al. 2022). Used to
    translate "N% fewer tokens at fixed loss" into a model-scale statement; the
    pipeline-specific deltas come from the fits above, not from this formula.
    """
    return E + A / (params**alpha) + B / (tokens**beta)


__all__ = [
    "LossFit",
    "bootstrap_gain",
    "chinchilla_tokens",
    "effective_gain",
    "effective_tokens",
    "fit_loss_curve",
    "projected_loss",
]
