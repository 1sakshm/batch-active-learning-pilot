"""Shared helpers for dim-parameterised synthetic landscapes."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

REGISTRY_VERSION = "v2.0"


@dataclass
class UnitBoxLandscape:
    """Unit-hypercube landscape with a declared optimum and optional noise."""

    name: str
    dim: int = 2
    noise_scale: float = 0.0
    heteroscedastic: bool = False
    _opt: np.ndarray = field(init=False, repr=False)
    _declared_max_x: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.dim < 2:
            raise ValueError("dim must be >= 2")
        self.bounds = (np.zeros(self.dim), np.ones(self.dim))
        self._opt = self._default_optimum()
        # Declared max is a seeded local probe of true_response; generator centre `_opt` is unchanged.
        self._declared_max_x = self._refine_declared_max(self._opt)

    def _default_optimum(self) -> np.ndarray:
        loc = np.full(self.dim, 0.5)
        loc[0], loc[1] = 0.72, 0.68
        return loc

    def extra_dim_scale(self) -> float:
        """Keep extra-coordinate effects O(1) for d>8; d<=8 matches locked EXP-0009 maps."""
        extra = max(int(self.dim) - 2, 1)
        return float(min(1.0, 6.0 / extra))

    def true_response(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def regime(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        return (x[:, 0] > 0.5).astype(int)

    def noise_std(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        if not self.heteroscedastic:
            return np.full(x.shape[0], self.noise_scale)
        dist = np.linalg.norm(x - self._opt, axis=1)
        return self.noise_scale * (0.2 + dist)

    def is_feasible(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        lo, hi = self.bounds
        return np.all((x >= lo) & (x <= hi), axis=1)

    def _refine_declared_max(self, loc: np.ndarray) -> np.ndarray:
        """Seeded local probe so regret uses a point the generator actually attains."""
        rng = np.random.default_rng(0)
        loc = np.asarray(loc, dtype=float).ravel()
        n_local = 4000 if self.dim <= 8 else 6000
        scale = 0.06 if self.dim <= 8 else 0.05
        pts_local = np.clip(loc + rng.normal(0.0, scale, size=(n_local, self.dim)), 0.0, 1.0)
        n_global = 2000 if self.dim <= 8 else 4000
        pts_global = rng.random((n_global, self.dim))
        pts = np.vstack([loc[None, :], pts_local, pts_global])
        feas = self.is_feasible(pts)
        if np.any(feas):
            pts = pts[feas]
        y = self.true_response(pts)
        return pts[int(np.argmax(y))].copy()

    def optimum_location(self) -> np.ndarray:
        return np.array(getattr(self, "_declared_max_x", self._opt), dtype=float)

    def optimum_value(self) -> float:
        return float(self.true_response(self.optimum_location()[None, :])[0])

    def classification_label(self, x: np.ndarray, quantile: float = 0.95) -> np.ndarray:
        y = self.true_response(x)
        return (y >= np.quantile(y, quantile)).astype(int)

    def verify_optimum_grid(self, n: int = 200) -> dict[str, float]:
        """Dense grid in 2D; independent random probe plus declared opt in higher D."""
        rng = np.random.default_rng(1)
        declared_x = self.optimum_location()[None, :]
        if self.dim == 2:
            grid = np.linspace(0, 1, n)
            xx, yy = np.meshgrid(grid, grid, indexing="ij")
            pts = np.column_stack([xx.ravel(), yy.ravel()])
        else:
            pts = rng.random((min(8000, n * 40), self.dim))
        pts = np.vstack([declared_x, pts])
        y = self.true_response(pts)
        idx = int(np.argmax(y))
        declared = self.optimum_value()
        return {
            "grid_max": float(y[idx]),
            "declared_opt": declared,
            "abs_gap": abs(float(y[idx]) - declared),
            "grid_argmax_x0": float(pts[idx, 0]),
            "grid_argmax_x1": float(pts[idx, 1]),
        }


def normalised_simple_regret(values: np.ndarray, opt: float, span: float) -> np.ndarray:
    """Simple regret normalised by response span."""
    span = max(span, 1e-12)
    return (opt - np.maximum.accumulate(values)) / span
