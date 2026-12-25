"""Campaign-level metrics: regret, coverage, calibration."""

from __future__ import annotations

import numpy as np

from amcpal.benchmarks.base import normalised_simple_regret
from amcpal.conformal.split import coverage
from amcpal.types import CampaignResult, CycleLog


def _trapz(y: np.ndarray) -> float:
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(y, dx=1.0))


def auc_regret(y_trues: np.ndarray, opt: float, span: float) -> float:
    """Area under normalised simple-regret curve (trapezoid)."""
    return _trapz(normalised_simple_regret(y_trues, opt, span))


def auc_regret_seq(y_trues: np.ndarray, opt: float, span: float, n_init: int) -> float | None:
    """AUC of simple regret on sequential queries; incumbent includes the warm start."""
    y = np.asarray(y_trues, dtype=float).ravel()
    if len(y) == 0:
        return None
    regret = normalised_simple_regret(y, opt, span)
    start = int(max(0, min(int(n_init), len(regret))))
    seq = regret[start:]
    return None if len(seq) == 0 else _trapz(seq)


def init_best_regret(y_trues: np.ndarray, opt: float, span: float, n_init: int) -> float | None:
    """Normalised regret of the best warm-start observation; None if n_init=0."""
    y = np.asarray(y_trues, dtype=float).ravel()
    n_init = int(max(0, min(int(n_init), len(y))))
    if n_init <= 0:
        return None
    return float(normalised_simple_regret(y[:n_init], opt, span)[-1])


def first_cycle_ls_free(logs: list[CycleLog], threshold: float = 0.5) -> int | None:
    """First logged cycle with fitted-GP lengthscale-at-bound fraction below threshold."""
    for lg in logs:
        frac = (lg.extra or {}).get("ls_at_bound_frac")
        if frac is None:
            continue
        if float(frac) < float(threshold):
            return int(lg.cycle)
    return None


def window_diagnostics(
    x_init: np.ndarray,
    x_new: np.ndarray,
    window: tuple[np.ndarray, np.ndarray],
    bounds: tuple[np.ndarray, np.ndarray],
    x_opt: np.ndarray,
) -> dict:
    """Legacy-window summary: does the window hold the optimum, how far is the nearest prior point,
    and at which new-query index (0-based, censored to len(x_new)) a method first leaves the window."""
    w_lo, w_hi = (np.asarray(b, dtype=float) for b in window)
    lo, hi = (np.asarray(b, dtype=float) for b in bounds)
    scale = np.where(hi > lo, hi - lo, 1.0)
    x_opt = np.asarray(x_opt, dtype=float).ravel()
    inside = lambda pts: np.all((pts >= w_lo - 1e-12) & (pts <= w_hi + 1e-12), axis=1)
    x_new = np.atleast_2d(np.asarray(x_new, dtype=float)).reshape(-1, len(lo))
    outside = np.flatnonzero(~inside(x_new)) if len(x_new) else np.array([], dtype=int)
    x_init = np.atleast_2d(np.asarray(x_init, dtype=float)).reshape(-1, len(lo))
    dist = float(np.min(np.linalg.norm((x_init - x_opt) / scale, axis=1))) if len(x_init) else None
    return {
        "init_window_lo": w_lo.tolist(),
        "init_window_hi": w_hi.tolist(),
        "init_window_contains_opt": bool(inside(x_opt[None, :])[0]),
        "init_opt_distance": dist,
        "first_cycle_leaves_window": int(outside[0]) if len(outside) else int(len(x_new)),
        "leaves_window_censored": bool(len(outside) == 0),
        "frac_new_in_window": float(1.0 - len(outside) / len(x_new)) if len(x_new) else None,
    }


def terminal_regret(y_trues: np.ndarray, opt: float, span: float) -> float:
    regret = normalised_simple_regret(y_trues, opt, span)
    return float(regret[-1])


def hitting_fields(
    y_trues: np.ndarray,
    opt: float,
    span: float,
    n_init: int,
    top_threshold: float | None = None,
) -> dict:
    """Improvements after the shared initial design, plus censored hitting times."""
    y = np.asarray(y_trues, dtype=float).ravel()
    n_obs = int(len(y))
    if n_obs == 0:
        return {
            "n_improvements": 0,
            "n_seq_improvements": 0,
            "improved_on_init": False,
            "hit_time_eps": 1,
            "hit_time_top5": None,
            "censored_eps": True,
            "n_obs": 0,
        }
    best = np.maximum.accumulate(y)
    n_imp = int(np.sum(np.diff(best) > 1e-12))
    n_init = int(max(0, min(n_init, n_obs)))
    if n_init <= 0:
        n_seq = n_imp
    else:
        n_seq = int(np.sum(np.diff(best[n_init - 1 :]) > 1e-12))
    regret = normalised_simple_regret(y, opt, span)
    hit_eps = next((i + 1 for i, r in enumerate(regret) if r <= 0.05), n_obs + 1)
    hit_top = None
    if top_threshold is not None:
        hit_top = next((i + 1 for i, v in enumerate(y) if v >= float(top_threshold)), n_obs + 1)
    return {
        "n_improvements": n_imp,
        "n_seq_improvements": n_seq,
        "improved_on_init": bool(n_seq > 0),
        "hit_time_eps": int(hit_eps),
        "hit_time_top5": None if hit_top is None else int(hit_top),
        "censored_eps": bool(hit_eps > n_obs),
        "n_obs": n_obs,
    }


def mean_wis(logs: list[CycleLog], alpha: float = 0.1) -> float | None:
    """Mean weighted interval score on cycles that emitted an interval."""
    vals: list[float] = []
    inv = 2.0 / max(alpha, 1e-12)
    for lg in logs:
        if lg.interval_lo is None or lg.interval_hi is None:
            continue
        lo, hi, y = float(lg.interval_lo), float(lg.interval_hi), float(lg.y)
        score = hi - lo
        if y < lo:
            score += inv * (lo - y)
        elif y > hi:
            score += inv * (y - hi)
        vals.append(score)
    return None if not vals else float(np.mean(vals))


def summarise_campaign(
    result: CampaignResult,
    opt: float,
    span: float,
    top_threshold: float | None = None,
) -> dict:
    """Aggregate optimisation and uncertainty metrics from logs."""
    logs = result.logs
    covered = [lg.covered for lg in logs if lg.covered is not None]
    widths = [
        (lg.interval_hi - lg.interval_lo)
        for lg in logs
        if lg.interval_lo is not None and lg.interval_hi is not None
    ]
    cell_hits: dict[int, list[float]] = {}
    oracle_hits: dict[int, list[float]] = {}
    for lg in logs:
        if lg.covered is None:
            continue
        cell_hits.setdefault(int(lg.cell), []).append(float(lg.covered))
        oracle = (lg.extra or {}).get("oracle_regime")
        if oracle is not None:
            oracle_hits.setdefault(int(oracle), []).append(float(lg.covered))
    cell_cov = {str(k): float(np.mean(v)) for k, v in cell_hits.items() if v}
    oracle_cov = {str(k): float(np.mean(v)) for k, v in oracle_hits.items() if v}
    cell_vals = list(cell_cov.values())
    n_init = int(len(result.y_trues) - len(logs))
    hits = hitting_fields(result.y_trues, opt, span, n_init, top_threshold=top_threshold)
    y = np.asarray(result.y_trues, dtype=float).ravel()
    return {
        "strategy": result.strategy,
        "seed": result.seed,
        "auc_regret": auc_regret(y, opt, span) if len(y) else None,
        "auc_regret_seq": auc_regret_seq(y, opt, span, n_init),
        "init_best_regret": init_best_regret(y, opt, span, n_init),
        "first_cycle_ls_free": first_cycle_ls_free(logs),
        "terminal_regret": terminal_regret(y, opt, span) if len(y) else None,
        "best_value": float(np.max(y)) if len(y) else None,
        "marginal_coverage": float(np.mean(covered)) if covered else None,
        "mean_interval_width": float(np.mean(widths)) if widths else None,
        "mean_wis": mean_wis(logs),
        "n_cycles": len(logs),
        "n_coverage_events": len(covered),
        "coverage_by_cell": cell_cov or None,
        "worst_cell_coverage": None if not cell_vals else float(min(cell_vals)),
        "between_cell_coverage_gap": None if len(cell_vals) < 2 else float(max(cell_vals) - min(cell_vals)),
        "coverage_by_oracle_regime": oracle_cov or None,
        "worst_oracle_coverage": None if not oracle_cov else float(min(oracle_cov.values())),
        **hits,
    }


def early_cycle_diagnostics(x_init: np.ndarray, y_init: np.ndarray, pool: np.ndarray) -> dict:
    """Observable GP diagnostics from the initial design only (Q5 features)."""
    from amcpal.acquisition import expected_improvement
    from amcpal.gp import GPConfig, GPRPosterior

    x_init = np.atleast_2d(np.asarray(x_init, dtype=float))
    y_init = np.asarray(y_init, dtype=float).ravel()
    if x_init.size == 0 or len(y_init) < 2:
        return {
            "init_r2": None,
            "init_mean_std": None,
            "init_y_std": None if len(y_init) == 0 else float(np.std(y_init)),
            "init_ei_frac_pos": None,
            "init_pool_mean_std": None,
            "n_init_diag": int(len(y_init)),
        }
    d = max(int(x_init.shape[1]), 1)
    gp = GPRPosterior.fit(x_init, y_init, GPConfig(lengthscale=0.25 * np.sqrt(d), variance=1.0, noise=1e-4))
    mean_i, var_i = gp.predict(x_init)
    ss_res = float(np.sum((y_init - mean_i) ** 2))
    ss_tot = float(np.sum((y_init - np.mean(y_init)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    pmean, pvar = gp.predict(pool)
    pstd = np.sqrt(np.maximum(pvar, 0.0))
    ei = expected_improvement(pmean, pstd, float(np.max(y_init)))
    return {
        "init_r2": float(r2),
        "init_mean_std": float(np.mean(np.sqrt(np.maximum(var_i, 0.0)))),
        "init_y_std": float(np.std(y_init)),
        "init_ei_frac_pos": float(np.mean(ei > 1e-6)),
        "init_pool_mean_std": float(np.mean(pstd)),
        "n_init_diag": int(len(y_init)),
    }


def reconstruct_coverage(logs: list[CycleLog]) -> list[bool | None]:
    """Reconstruct coverage events from append-only logs."""
    return [lg.covered for lg in logs]
