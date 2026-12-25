"""Candidate pool generation and initial design utilities."""

from __future__ import annotations

import numpy as np
from scipy.stats import qmc


def make_pool(bounds: tuple[np.ndarray, np.ndarray], n: int, seed: int) -> np.ndarray:
    """Uniform random candidate pool in [lo, hi]."""
    lo, hi = bounds
    rng = np.random.default_rng(seed)
    return lo + rng.random((n, len(lo))) * (hi - lo)


def sobol_points(bounds: tuple[np.ndarray, np.ndarray], n: int, seed: int) -> np.ndarray:
    """Sobol quasi-random points scaled to bounds."""
    lo, hi = bounds
    dim = len(lo)
    engine = qmc.Sobol(d=dim, scramble=True, seed=seed)
    u = engine.random(n)
    return qmc.scale(u, lo, hi)


def initial_design(bounds: tuple[np.ndarray, np.ndarray], n: int, seed: int) -> np.ndarray:
    """Shared initial design via Sobol for all strategies."""
    return sobol_points(bounds, n, seed)


def window_bounds(
    bounds: tuple[np.ndarray, np.ndarray], width: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy process window: sub-box of relative side `width`, centre seeded so it fits inside bounds."""
    lo, hi = (np.asarray(b, dtype=float) for b in bounds)
    if not 0.0 < float(width) <= 1.0:
        raise ValueError("window width must lie in (0, 1]")
    rng = np.random.default_rng(int(seed) + 20011)  # distinct stream from pool/init/noise
    side = float(width) * (hi - lo)
    start = lo + rng.random(len(lo)) * (hi - lo - side)
    return start, start + side


def snap_to_pool(points: np.ndarray, pool: np.ndarray, bounds, exclude: np.ndarray | None = None) -> np.ndarray:
    """Greedy nearest unused pool row (normalised coordinates) for each point; keeps prefixes nested."""
    lo, hi = (np.asarray(b, dtype=float) for b in bounds)
    scale = np.where(hi > lo, hi - lo, 1.0)
    pool_n = (pool - lo) / scale
    used = np.zeros(len(pool), dtype=bool) if exclude is None else np.asarray(exclude, dtype=bool).copy()
    out = []
    for p in np.atleast_2d(points):
        dist = np.linalg.norm(pool_n - (p - lo) / scale, axis=1)
        dist[used] = np.inf
        idx = int(np.argmin(dist))
        used[idx] = True
        out.append(pool[idx])
    return np.asarray(out, dtype=float)


def maximin_fill(pool: np.ndarray, x_obs: np.ndarray, k: int = 1) -> np.ndarray:
    """Greedy maximin distance from observed points."""
    if len(x_obs) == 0:
        return pool[:k]
    dists = np.min(np.linalg.norm(pool[:, None, :] - x_obs[None, :, :], axis=-1), axis=1)
    idx = np.argsort(-dists)[:k]
    return pool[idx]
