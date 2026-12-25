"""Shared sequential campaign loop with paired starts and JSONL logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from amcpal.metrics import early_cycle_diagnostics, summarise_campaign, window_diagnostics
from amcpal.sampling import initial_design, make_pool, snap_to_pool, window_bounds
from amcpal.types import CampaignConfig, CampaignResult, CycleLog


def design_bounds(landscape, config: CampaignConfig):
    """Full box, or the seeded legacy sub-box when config.init_window is set."""
    if config.init_window is None:
        return landscape.bounds
    return window_bounds(landscape.bounds, float(config.init_window), config.seed)


def shared_design(landscape, pool: np.ndarray, n: int, config: CampaignConfig) -> np.ndarray:
    """First n shared Sobol points (inside the design box); snapped to unused rows for discrete oracles."""
    pts = initial_design(design_bounds(landscape, config), int(n), config.seed)
    if getattr(landscape, "discrete_pool", False):
        return snap_to_pool(pts, pool, landscape.bounds)
    return pts


def observe(
    landscape,
    x: np.ndarray,
    rng: np.random.Generator,
    noise_std: float,
) -> tuple[float, float]:
    """Return noisy observation and noise-free truth."""
    x = np.atleast_2d(x)
    y_true = float(landscape.true_response(x)[0])
    std = float(landscape.noise_std(x)[0]) if hasattr(landscape, "noise_std") else noise_std
    std = max(std, noise_std)
    y = y_true + rng.normal(0.0, std) if std > 0 else y_true
    return y, y_true


def _cold_start_choice(landscape, pool: np.ndarray, n_obs: int, config: CampaignConfig) -> dict:
    """Next shared scrambled-Sobol point (same prefix as the warm start); used until two observations exist."""
    n_next = int(n_obs) + 1
    seq = shared_design(landscape, pool, n_next, config)
    x_new = np.asarray(seq[n_next - 1], dtype=float).ravel()
    return {
        "x": x_new,
        "propensity": 1.0,
        "acquisition": "cold_start_sobol",
        "extra": {"cold_start": True},
    }


def run_campaign(
    strategy_fn: Callable,
    landscape,
    pool: np.ndarray,
    x_init: np.ndarray,
    y_init: np.ndarray,
    y_true_init: np.ndarray,
    config: CampaignConfig,
    log_path: Path | None = None,
) -> CampaignResult:
    """Execute one strategy with fixed pool, init, and budget."""
    acq_rng = np.random.default_rng(config.seed)
    noise_rng = np.random.default_rng(config.seed + 10007)
    d = int(len(landscape.bounds[0]))
    x_init = np.asarray(x_init, dtype=float)
    if x_init.size == 0:
        x_obs = np.empty((0, d), dtype=float)
        y_obs = np.empty((0,), dtype=float)
        y_true_obs = np.empty((0,), dtype=float)
    else:
        x_obs = np.atleast_2d(x_init)
        y_obs = np.asarray(y_init, dtype=float).ravel()
        y_true_obs = np.asarray(y_true_init, dtype=float).ravel()
    logs: list[CycleLog] = []
    strategy_name = getattr(strategy_fn, "__name__", "strategy")

    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("")  # overwrite; reruns must not append to a prior campaign

    for t in range(config.n_init, config.budget):
        if len(y_obs) < 2:
            choice = _cold_start_choice(landscape, pool, len(y_obs), config)
        else:
            choice = strategy_fn(
                landscape=landscape,
                pool=pool,
                x_obs=x_obs,
                y_obs=y_obs,
                y_true_obs=y_true_obs,
                cycle=t,
                rng=acq_rng,
                config=config,
                logs=logs,
            )
        extra = dict(choice.get("extra") or {})
        if extra.get("cold_start"):
            extra["cold_start"] = True
        x_new = np.asarray(choice["x"], dtype=float).ravel()
        y_new, y_true_new = observe(landscape, x_new, noise_rng, config.noise_std)
        x_obs = np.vstack([x_obs, x_new.reshape(1, -1)])
        y_obs = np.append(y_obs, y_new)
        y_true_obs = np.append(y_true_obs, y_true_new)
        lo, hi = choice.get("interval_lo"), choice.get("interval_hi")
        covered = None
        if lo is not None and hi is not None:
            covered = bool(float(lo) <= y_new <= float(hi))
        entry = CycleLog(
            cycle=t,
            x=x_new.tolist(),
            y=float(y_new),
            y_true=float(y_true_new),
            cell=choice.get("cell", -1),
            interval_lo=None if lo is None else float(lo),
            interval_hi=None if hi is None else float(hi),
            set_size=choice.get("set_size"),
            covered=covered,
            propensity=float(choice.get("propensity", 1.0)),
            alpha_cell=choice.get("alpha_cell"),
            acquisition=choice.get("acquisition", ""),
            strategy=strategy_name,
            extra=extra,
        )
        logs.append(entry)
        if log_path:
            with log_path.open("a") as f:
                f.write(json.dumps(entry.to_dict()) + "\n")

    pool_y = landscape.true_response(pool)
    span = float(np.max(pool_y) - np.min(pool_y))
    top5 = float(np.quantile(pool_y, 0.95))
    metrics = summarise_campaign(
        CampaignResult(strategy_name, config.seed, x_obs, y_obs, y_true_obs, logs, {}),
        landscape.optimum_value(),
        span,
        top_threshold=top5,
    )
    n_init = int(config.n_init)
    metrics.update(early_cycle_diagnostics(x_obs[:n_init], y_obs[:n_init], pool))
    if config.init_window is not None:
        metrics.update(
            window_diagnostics(
                x_obs[:n_init], x_obs[n_init:], design_bounds(landscape, config), landscape.bounds, landscape.optimum_location()
            )
        )
    return CampaignResult(strategy_name, config.seed, x_obs, y_obs, y_true_obs, logs, metrics)


def build_paired_setup(landscape, pool_size: int, config: CampaignConfig):
    """Identical pool and initial design for all strategies. Discrete oracles supply their own pool."""
    if getattr(landscape, "discrete_pool", False):
        pool = np.asarray(landscape.candidate_pool(), dtype=float)
    else:
        pool = make_pool(landscape.bounds, pool_size, config.seed + 1000)
    d = int(len(landscape.bounds[0]))
    if int(config.n_init) <= 0:
        return pool, np.empty((0, d), dtype=float), np.empty((0,), dtype=float), np.empty((0,), dtype=float)
    x_init = shared_design(landscape, pool, config.n_init, config)
    noise_rng = np.random.default_rng(config.seed + 10007)
    y_init, y_true_init = [], []
    for x in x_init:
        y, yt = observe(landscape, x, noise_rng, config.noise_std)
        y_init.append(y)
        y_true_init.append(yt)
    return pool, x_init, np.array(y_init), np.array(y_true_init)
