"""Active Mondrian Conformal Prediction for sequential optimisation (AMCP-AL)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from amcpal.conformal.aci import aci_update
from amcpal.conformal.fcs import importance_weights, weighted_quantile
from amcpal.conformal.mondrian import assign_cells, mondrian_intervals, mondrian_quantiles
from amcpal.conformal.split import nonconformity_abs_residual, split_quantile


@dataclass
class AMCPState:
    """Cycle-dependent Mondrian conformal state."""

    alpha_global: float = 0.1
    alpha_by_cell: dict[object, float] = field(default_factory=dict)
    gamma: float = 0.05
    min_cell: int = 3
    use_fcs: bool = False
    epsilon_mix: float = 0.1

    def alpha_for(self, cell: object) -> float:
        return self.alpha_by_cell.get(cell, self.alpha_global)

    def update_after_reveal(self, cell: object, covered: bool) -> None:
        """Adaptive miscoverage update per cell and globally."""
        self.alpha_global = aci_update(self.alpha_for(cell), covered, self.gamma)
        self.alpha_by_cell[cell] = aci_update(self.alpha_for(cell), covered, self.gamma)


def cross_fitted_scores(
    x: np.ndarray,
    y: np.ndarray,
    fit_predict_fn,
    n_folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Leakage-safe cross-fitted nonconformity scores."""
    n = len(y)
    if n < 2:
        pred = fit_predict_fn(x, y, x)
        return nonconformity_abs_residual(y, pred)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, min(n_folds, n))
    scores = np.zeros(n, dtype=float)
    for fold_idx in folds:
        mask = np.ones(n, dtype=bool)
        mask[fold_idx] = False
        if mask.sum() == 0:
            pred = fit_predict_fn(x, y, x[fold_idx])
            scores[fold_idx] = np.abs(y[fold_idx] - pred)
            continue
        pred = fit_predict_fn(x[mask], y[mask], x[fold_idx])
        scores[fold_idx] = np.abs(y[fold_idx] - pred)
    return scores


def amcp_intervals(
    mean: np.ndarray,
    x_query: np.ndarray,
    cal_x: np.ndarray,
    cal_y: np.ndarray,
    cal_scores: np.ndarray,
    cal_cells: np.ndarray,
    cell_fn,
    state: AMCPState,
    cal_propensity: np.ndarray | None = None,
    uniform_prob: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[object, float]]:
    """Compute AMCP-AL intervals with adaptive alpha and optional FCS."""
    query_cells = assign_cells(x_query, cell_fn)
    quantiles: dict[object, float] = {}
    if state.use_fcs and cal_propensity is not None:
        w = importance_weights(cal_propensity, uniform_prob)
        g_q = weighted_quantile(cal_scores, w, 1 - state.alpha_global)
        quantiles["__global__"] = g_q
        for cell in np.unique(cal_cells):
            mask = cal_cells == cell
            if mask.sum() >= state.min_cell:
                quantiles[cell] = weighted_quantile(
                    cal_scores[mask], w[mask], 1 - state.alpha_for(cell)
                )
            else:
                quantiles[cell] = g_q
    else:
        # Per-cell adaptive alpha via mondrian_quantiles with varying alpha
        g_q = split_quantile(cal_scores, state.alpha_global)
        quantiles["__global__"] = g_q
        for cell in np.unique(cal_cells):
            mask = cal_cells == cell
            alpha_c = state.alpha_for(cell)
            if mask.sum() >= state.min_cell:
                quantiles[cell] = split_quantile(cal_scores[mask], alpha_c)
            else:
                quantiles[cell] = g_q
    lo, hi = mondrian_intervals(mean, query_cells, quantiles)
    width = hi - lo
    return lo, hi, width, quantiles


def epsilon_greedy_propensity(
    pool_size: int,
    rank: int,
    epsilon: float,
) -> float:
    """Propensity under epsilon-uniform mixture policy (rank 0 = chosen)."""
    uniform = 1.0 / pool_size
    greedy = 1.0 - epsilon
    if rank == 0:
        return epsilon * uniform + greedy
    return epsilon * uniform
