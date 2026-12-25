"""Feedback covariate-shift weights from logged acquisition propensities."""

from __future__ import annotations

import numpy as np


def importance_weights(
    propensity: np.ndarray,
    uniform_prob: float,
    eps: float = 1e-8,
) -> np.ndarray:
    """Inverse-propensity style weights; uniform_prob is 1/|pool|."""
    p = np.maximum(propensity, eps)
    return uniform_prob / p


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted quantile for FCS-adjusted conformal calibration."""
    if len(values) == 0:
        return np.inf
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w) / np.sum(w)
    idx = int(np.searchsorted(cw, q, side="left"))
    idx = min(idx, len(v) - 1)
    return float(v[idx])
