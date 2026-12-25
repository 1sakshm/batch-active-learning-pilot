"""Static Mondrian conformal prediction with cell-specific quantiles."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from amcpal.conformal.split import predict_interval, split_quantile


def assign_cells(x: np.ndarray, cell_fn) -> np.ndarray:
    """Map candidates to Mondrian cell labels."""
    return np.asarray([cell_fn(row) for row in np.atleast_2d(x)], dtype=object)


def mondrian_quantiles(
    scores: np.ndarray,
    cells: np.ndarray,
    alpha: float,
    global_scores: np.ndarray | None = None,
    min_cell: int = 3,
) -> dict[object, float]:
    """Cell-wise quantiles with hierarchical fallback to global calibration."""
    by_cell: dict[object, list[float]] = defaultdict(list)
    for s, c in zip(scores, cells, strict=True):
        by_cell[c].append(float(s))
    g_scores = global_scores if global_scores is not None else scores
    g_q = split_quantile(np.asarray(g_scores), alpha)
    out: dict[object, float] = {"__global__": g_q}
    for c, vals in by_cell.items():
        if len(vals) >= min_cell:
            out[c] = split_quantile(np.asarray(vals), alpha)
        else:
            out[c] = g_q
    return out


def mondrian_intervals(
    mean: np.ndarray,
    cell_labels: np.ndarray,
    quantiles: dict[object, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Build intervals using cell quantiles and global fallback."""
    lo = np.empty_like(mean, dtype=float)
    hi = np.empty_like(mean, dtype=float)
    g_q = quantiles.get("__global__", np.inf)
    for i, c in enumerate(cell_labels):
        q = quantiles.get(c, g_q)
        lo[i] = mean[i] - q
        hi[i] = mean[i] + q
    return lo, hi
