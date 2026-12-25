"""Two-regime piecewise-smooth 2D landscape for the scientific miniature."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PiecewiseSmooth2D:
    """Deterministic 2D landscape with regime boundary at x0=0.5 and narrow optimum."""

    name: str = "piecewise_smooth_2d"
    dim: int = 2
    boundary: float = 0.5
    optimum: tuple[float, float] = (0.82, 0.73)
    heteroscedastic: bool = False
    noise_scale: float = 0.05

    def __post_init__(self) -> None:
        self.bounds = (np.zeros(self.dim), np.ones(self.dim))

    def true_response(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        x0, x1 = x[:, 0], x[:, 1]
        # Regime A (x0 <= boundary): broad quadratic bowl
        bowl_a = -((x0 - 0.25) ** 2 + 4.0 * (x1 - 0.35) ** 2)
        # Regime B (x0 > boundary): shifted bowl with narrow Gaussian peak at optimum
        bowl_b = -2.0 * ((x0 - 0.75) ** 2 + (x1 - 0.55) ** 2)
        peak = 3.5 * np.exp(-((x0 - self.optimum[0]) ** 2 + (x1 - self.optimum[1]) ** 2) / 0.002)
        y = np.where(x0 <= self.boundary, bowl_a, bowl_b + peak)
        return y

    def regime(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        return np.where(x[:, 0] <= self.boundary, 0, 1)

    def noise_std(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        base = self.noise_scale if self.heteroscedastic else 0.0
        if not self.heteroscedastic:
            return np.zeros(x.shape[0])
        # Higher noise away from optimum
        y = self.true_response(x)
        return base * (1.0 + 0.5 * (self.optimum_value() - y))

    def is_feasible(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        lo, hi = self.bounds
        return np.all((x >= lo) & (x <= hi), axis=1)

    def optimum_value(self) -> float:
        return float(self.true_response(np.array([self.optimum]))[0])

    def optimum_location(self) -> np.ndarray:
        return np.array(self.optimum, dtype=float)

    def classification_label(self, x: np.ndarray, quantile: float = 0.95) -> np.ndarray:
        """Rare-target view: top (1-quantile) fraction of true response."""
        y = self.true_response(x)
        thr = np.quantile(y, quantile)
        return (y >= thr).astype(int)

    def verify_optimum_grid(self, n: int = 200) -> dict[str, float]:
        """Independent dense-grid verification for audit."""
        grid = np.linspace(0, 1, n)
        xx, yy = np.meshgrid(grid, grid, indexing="ij")
        pts = np.column_stack([xx.ravel(), yy.ravel()])
        y = self.true_response(pts)
        idx = int(np.argmax(y))
        return {
            "grid_max": float(y[idx]),
            "declared_opt": self.optimum_value(),
            "abs_gap": abs(float(y[idx]) - self.optimum_value()),
            "grid_argmax_x0": float(pts[idx, 0]),
            "grid_argmax_x1": float(pts[idx, 1]),
        }
