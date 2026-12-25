"""Kernel functions for Gaussian-process surrogates."""

from __future__ import annotations

import numpy as np


def rbf_kernel(
    x_a: np.ndarray,
    x_b: np.ndarray,
    lengthscale: float | np.ndarray = 1.0,
    variance: float = 1.0,
) -> np.ndarray:
    """Squared-exponential (RBF) kernel with optional ARD lengthscales."""
    x_a = np.atleast_2d(x_a)
    x_b = np.atleast_2d(x_b)
    ls = np.asarray(lengthscale, dtype=float)
    if ls.ndim == 0:
        ls = np.full(x_a.shape[1], float(ls))
    diff = (x_a[:, None, :] - x_b[None, :, :]) / ls
    sq = np.sum(diff * diff, axis=-1)
    return variance * np.exp(-0.5 * sq)


def kernel_diag(x: np.ndarray, variance: float = 1.0) -> np.ndarray:
    """Diagonal of an RBF kernel matrix."""
    return np.full(x.shape[0], variance, dtype=float)
