"""Closed-form Gaussian-process posterior from first principles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from amcpal.kernels import kernel_diag, rbf_kernel


@dataclass
class GPConfig:
    """Fixed hyperparameters for deterministic reference comparisons."""

    lengthscale: float | np.ndarray = 1.0
    variance: float = 1.0
    noise: float = 1e-6


@dataclass
class GPRPosterior:
    """Fitted GP with cached Cholesky factorisation."""

    x_train: np.ndarray
    y_train: np.ndarray
    config: GPConfig
    alpha: np.ndarray
    chol: tuple

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, config: GPConfig | None = None) -> GPRPosterior:
        """Fit GP with fixed hyperparameters (MLE-II optional elsewhere)."""
        cfg = config or GPConfig()
        x = np.atleast_2d(x)
        y = np.asarray(y, dtype=float).ravel()
        k = rbf_kernel(x, x, cfg.lengthscale, cfg.variance)
        k[np.diag_indices_from(k)] += cfg.noise
        chol = cho_factor(k, lower=True, check_finite=False)
        alpha = cho_solve(chol, y, check_finite=False)
        return cls(x, y, cfg, alpha, chol)

    def predict(self, x_star: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return posterior mean and variance at query points."""
        x_star = np.atleast_2d(x_star)
        k_s = rbf_kernel(x_star, self.x_train, self.config.lengthscale, self.config.variance)
        mean = k_s @ self.alpha
        v = cho_solve(self.chol, k_s.T, check_finite=False)
        var = kernel_diag(x_star, self.config.variance) - np.sum(k_s * v.T, axis=1)
        return mean, np.maximum(var, 0.0)

    def std(self, x_star: np.ndarray) -> np.ndarray:
        """Posterior standard deviation."""
        return np.sqrt(self.predict(x_star)[1])
