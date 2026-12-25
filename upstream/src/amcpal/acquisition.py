"""Acquisition functions implemented from first principles."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def expected_improvement(
    mean: np.ndarray,
    std: np.ndarray,
    best_f: float,
    xi: float = 0.0,
) -> np.ndarray:
    """EI for maximisation."""
    std = np.maximum(std, 1e-12)
    z = (mean - best_f - xi) / std
    return (mean - best_f - xi) * norm.cdf(z) + std * norm.pdf(z)


def upper_confidence_bound(mean: np.ndarray, std: np.ndarray, beta: float = 2.0) -> np.ndarray:
    """UCB for maximisation."""
    return mean + np.sqrt(beta) * std


def probability_of_improvement(
    mean: np.ndarray,
    std: np.ndarray,
    best_f: float,
    xi: float = 0.0,
) -> np.ndarray:
    """PI for maximisation."""
    std = np.maximum(std, 1e-12)
    z = (mean - best_f - xi) / std
    return norm.cdf(z)


def conformal_width_acquisition(interval_width: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Prefer informative wide intervals at promising locations (CBO-style)."""
    width = np.maximum(interval_width, 1e-12)
    return mean + width
