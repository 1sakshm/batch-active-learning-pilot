"""Standard split conformal prediction intervals."""

from __future__ import annotations

import numpy as np


def nonconformity_abs_residual(y: np.ndarray, y_hat: np.ndarray) -> np.ndarray:
    """Absolute residual score for regression."""
    return np.abs(y - y_hat)


def split_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split conformal quantile (conservative)."""
    n = len(scores)
    if n == 0:
        return np.inf
    q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, q_level, method="higher"))


def predict_interval(mean: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric interval around point predictions."""
    return mean - q, mean + q


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Empirical marginal coverage."""
    return float(np.mean((y >= lo) & (y <= hi)))
