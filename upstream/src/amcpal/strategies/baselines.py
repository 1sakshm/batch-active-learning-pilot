"""Baseline and model-guided acquisition strategies."""

from __future__ import annotations

import numpy as np

from amcpal.acquisition import conformal_width_acquisition, expected_improvement, upper_confidence_bound
from amcpal.conformal.amcp import AMCPState, amcp_intervals, cross_fitted_scores, epsilon_greedy_propensity
from amcpal.conformal.mondrian import assign_cells, mondrian_intervals, mondrian_quantiles
from amcpal.conformal.split import nonconformity_abs_residual
from amcpal.gp import GPConfig, GPRPosterior
from amcpal.sampling import maximin_fill, sobol_points
from amcpal.surrogates import EnsembleSurrogate, rf_predict


def _mask_observed(pool: np.ndarray, x_obs: np.ndarray) -> np.ndarray:
    """Boolean mask of pool points not yet observed (tolerance for duplicates)."""
    mask = np.ones(len(pool), dtype=bool)
    for i, p in enumerate(pool):
        if np.any(np.linalg.norm(x_obs - p, axis=1) < 1e-9):
            mask[i] = False
    return mask


def _available_mask(landscape, pool: np.ndarray, x_obs: np.ndarray) -> np.ndarray:
    """Unobserved and feasible pool points."""
    mask = _mask_observed(pool, x_obs)
    if hasattr(landscape, "is_feasible"):
        mask = mask & np.asarray(landscape.is_feasible(pool), dtype=bool)
    if not np.any(mask):
        return _mask_observed(pool, x_obs)
    return mask


def _gp_config(x_obs: np.ndarray) -> GPConfig:
    d = max(int(np.atleast_2d(x_obs).shape[1]), 1)
    return GPConfig(lengthscale=0.25 * np.sqrt(d), variance=1.0, noise=1e-4)


def _pick_top(acq: np.ndarray, mask: np.ndarray, epsilon: float, rng) -> tuple[int, float]:
    """Epsilon-greedy selection with logged propensity."""
    avail = np.where(mask)[0]
    if len(avail) == 0:
        return 0, 1.0 / max(len(acq), 1)
    acq_avail = acq[avail]
    if rng.random() < epsilon:
        rank_local = int(rng.integers(0, len(avail)))
        idx = int(avail[rank_local])
        prop = epsilon_greedy_propensity(len(acq), rank=1, epsilon=epsilon)
        return idx, prop
    best_local = int(np.argmax(acq_avail))
    idx = int(avail[best_local])
    prop = epsilon_greedy_propensity(len(acq), rank=0, epsilon=epsilon)
    return idx, prop


def strategy_random(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs):
  mask = _available_mask(landscape, pool, x_obs)
  avail = np.where(mask)[0]
  idx = int(rng.choice(avail))
  return {"x": pool[idx], "propensity": 1.0 / len(avail), "acquisition": "random"}


def strategy_qmc_pool(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs):
  """Nearest unused pool point to a scrambled Sobol target (QMC-in-pool)."""
  mask = _available_mask(landscape, pool, x_obs)
  avail = np.where(mask)[0]
  target = sobol_points(landscape.bounds, 1, seed=int(config.seed) * 1009 + int(cycle))[0]
  dist = np.linalg.norm(pool[avail] - target, axis=1)
  idx = int(avail[int(np.argmin(dist))])
  return {"x": pool[idx], "propensity": 1.0 / len(avail), "acquisition": "qmc_pool"}


def strategy_sobol(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs):
  """Backward-compatible name: true QMC-in-pool, not a cycle-index walk."""
  return strategy_qmc_pool(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs)


def strategy_maximin(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs):
  mask = _available_mask(landscape, pool, x_obs)
  avail = np.where(mask)[0]
  chosen = maximin_fill(pool[avail], x_obs, k=1)[0]
  idx = int(avail[np.argmin(np.linalg.norm(pool[avail] - chosen, axis=1))])
  return {"x": pool[idx], "propensity": 1.0 / len(avail), "acquisition": "maximin"}


def strategy_greedy_mean(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs):
  """Pure exploitation of the fixed-lengthscale GP posterior mean (no uncertainty term)."""
  mask = _available_mask(landscape, pool, x_obs)
  gp = GPRPosterior.fit(x_obs, y_obs, _gp_config(x_obs))
  mean, _ = gp.predict(pool)
  idx, prop = _pick_top(mean, mask, epsilon=0.0, rng=rng)
  return {"x": pool[idx], "propensity": prop, "acquisition": "greedy_mean"}


def strategy_greedy_mean_mle(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs):
  """Pure exploitation of the MLE Matern-5/2 ARD GP mean: same surrogate as gp_ei_mle, no EI term."""
  mask = _available_mask(landscape, pool, x_obs)
  mean, _, diag = _sklearn_gp_predict(x_obs, y_obs, pool, ard=True, normalize=True, n_restarts=1)
  idx, prop = _pick_top(mean, mask, epsilon=0.0, rng=rng)
  extra = _illposed_extra(diag, len(y_obs), int(np.atleast_2d(x_obs).shape[1]))
  return {"x": pool[idx], "propensity": prop, "acquisition": "greedy_mean_mle", "extra": extra}


def _illposed_extra(diag: dict, n_obs: int, d: int) -> dict:
    """Attach n/d and keep JSON-native types for cycle logs."""
    out = {k: v for k, v in diag.items()}
    out["n_obs_over_d"] = float(n_obs) / float(max(int(d), 1))
    return out


def _lengthscale_bound_frac(lengthscales, lo: float, hi: float) -> float:
    ls = np.atleast_1d(np.asarray(lengthscales, dtype=float)).ravel()
    if len(ls) == 0:
        return 1.0
    at = (ls <= float(lo) * 1.05) | (ls >= float(hi) * 0.95)
    return float(np.mean(at))


def _sklearn_kernel_diag(gpr) -> dict:
    """MLE lengthscales and noise from a fitted sklearn Constant*Matern+White kernel."""
    k = gpr.kernel_
    matern = k.k1.k2
    white = k.k2
    ls = np.atleast_1d(np.asarray(matern.length_scale, dtype=float)).ravel()
    bounds = matern.length_scale_bounds
    if np.ndim(bounds) == 1:
        lo, hi = float(bounds[0]), float(bounds[1])
    else:
        b = np.atleast_2d(bounds)
        lo, hi = float(np.min(b[:, 0])), float(np.max(b[:, 1]))
    return {
        "lengthscales": [float(v) for v in ls],
        "ls_at_bound_frac": _lengthscale_bound_frac(ls, lo, hi),
        "gp_noise": float(getattr(white, "noise_level", 1e-4)),
        "gp_fallback": False,
    }


def _botorch_kernel_diag(model) -> dict:
    """Lengthscales from a BoTorch/GPyTorch kernel; never raises into the fallback path."""
    mod = model.covar_module
    ls_mod = mod.base_kernel if hasattr(mod, "base_kernel") else mod
    ls = ls_mod.lengthscale.detach().reshape(-1).cpu().numpy()
    cons = getattr(ls_mod, "raw_lengthscale_constraint", None)
    if cons is None:
        cons = getattr(mod, "raw_lengthscale_constraint", None)
    lo = float(cons.lower_bound.min().item()) if cons is not None else 1e-2
    hi = float(cons.upper_bound.max().item()) if cons is not None else 8.0
    noise = float(model.likelihood.noise.mean().detach().cpu())
    return {
        "lengthscales": [float(v) for v in np.atleast_1d(ls)],
        "ls_at_bound_frac": _lengthscale_bound_frac(ls, lo, hi),
        "gp_noise": noise,
        "gp_fallback": False,
    }


def strategy_gp_ei_mle(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs):
  """EI with a fitted Matern-5/2 ARD GP (sklearn MLE, y standardised)."""
  mask = _available_mask(landscape, pool, x_obs)
  mean, std, diag = _sklearn_gp_predict(x_obs, y_obs, pool, ard=True, normalize=True, n_restarts=1)
  acq = expected_improvement(mean, std, float(np.max(y_obs)))
  idx, prop = _pick_top(acq, mask, epsilon=0.0, rng=rng)
  d = int(np.atleast_2d(x_obs).shape[1])
  extra = _illposed_extra(diag, len(y_obs), d)
  return {"x": pool[idx], "propensity": prop, "acquisition": "gp_ei_mle", "extra": extra}


def _sklearn_gp_predict(
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    pool: np.ndarray,
    *,
    ard: bool,
    normalize: bool,
    n_restarts: int,
    kernel: str = "matern",
    optimizer="fmin_l_bfgs_b",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit sklearn GP; fall back to the closed-form fixed-lengthscale GP on failure."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel

    x_obs = np.atleast_2d(np.asarray(x_obs, dtype=float))
    y_obs = np.asarray(y_obs, dtype=float).ravel()
    pool = np.atleast_2d(np.asarray(pool, dtype=float))
    d = max(int(x_obs.shape[1]), 1)
    fallback = {
        "lengthscales": [0.25 * float(np.sqrt(d))] * d,
        "ls_at_bound_frac": 1.0,
        "gp_noise": 1e-4,
        "gp_fallback": True,
    }
    ls0 = 0.25 * np.sqrt(d)
    length = np.full(d, ls0) if ard else ls0
    if kernel == "rbf":
        base = RBF(length_scale=length, length_scale_bounds=(1e-3, 4.0))
    else:
        base = Matern(length_scale=length, length_scale_bounds=(1e-2, 8.0), nu=2.5)
    kern = ConstantKernel(1.0, constant_value_bounds=(1e-3, 16.0)) * base + WhiteKernel(
        noise_level=1e-4, noise_level_bounds=(1e-8, 1e-1)
    )
    try:
        gpr = GaussianProcessRegressor(
            kernel=kern,
            normalize_y=bool(normalize),
            n_restarts_optimizer=int(n_restarts) if optimizer else 0,
            optimizer=optimizer,
            alpha=0.0,
            random_state=0,
        )
        gpr.fit(x_obs, y_obs)
        mean, std = gpr.predict(pool, return_std=True)
        return np.asarray(mean, dtype=float), np.asarray(std, dtype=float), _sklearn_kernel_diag(gpr)
    except Exception:
        gp = GPRPosterior.fit(x_obs, y_obs, _gp_config(x_obs))
        mean, var = gp.predict(pool)
        return mean, np.sqrt(var), fallback


def strategy_botorch_logei(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs):
  """Pool LogEI on a BoTorch SingleTaskGP (library default: RBF ARD kernel with dimension-scaled log-normal priors in BoTorch >= 0.12; standardised y)."""
  import os

  os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
  mask = _available_mask(landscape, pool, x_obs)
  try:
    import torch
    from botorch.acquisition.analytic import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.set_num_threads(1)
    x = torch.as_tensor(np.atleast_2d(x_obs), dtype=torch.double)
    y = torch.as_tensor(np.asarray(y_obs, dtype=float).ravel(), dtype=torch.double).unsqueeze(-1)
    y_std = y.std().clamp_min(1e-6)
    y_n = (y - y.mean()) / y_std
    torch.manual_seed(int(config.seed) * 1009 + int(cycle))
    model = SingleTaskGP(x, y_n)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    model.eval()
    pool_t = torch.as_tensor(np.atleast_2d(pool), dtype=torch.double).unsqueeze(1)
    acq_fn = LogExpectedImprovement(model, best_f=y_n.max())
    with torch.no_grad():
      acq = acq_fn(pool_t).reshape(-1).cpu().numpy()
    acq = np.asarray(acq, dtype=float)
    acq[~mask] = -np.inf
    idx, prop = _pick_top(acq, mask, epsilon=0.0, rng=rng)
    extra = {"gp_fallback": False, "n_obs_over_d": float(len(y_obs)) / max(int(x.shape[1]), 1)}
    try:
        extra.update(_illposed_extra(_botorch_kernel_diag(model), len(y_obs), int(x.shape[1])))
    except Exception:
        extra["ls_at_bound_frac"] = float("nan")
    return {"x": pool[idx], "propensity": prop, "acquisition": "botorch_logei", "extra": extra}
  except Exception:
    return strategy_gp_ei_mle(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs)


def strategy_gp_ei(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs):
  mask = _available_mask(landscape, pool, x_obs)
  gp = GPRPosterior.fit(x_obs, y_obs, _gp_config(x_obs))
  mean, var = gp.predict(pool)
  std = np.sqrt(var)
  acq = expected_improvement(mean, std, float(np.max(y_obs)))
  idx, prop = _pick_top(acq, mask, epsilon=0.0, rng=rng)
  return {"x": pool[idx], "propensity": prop, "acquisition": "gp_ei"}


def strategy_gp_ucb(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs):
  mask = _available_mask(landscape, pool, x_obs)
  gp = GPRPosterior.fit(x_obs, y_obs, _gp_config(x_obs))
  mean, var = gp.predict(pool)
  acq = upper_confidence_bound(mean, np.sqrt(var), beta=2.0)
  idx, prop = _pick_top(acq, mask, epsilon=0.0, rng=rng)
  return {"x": pool[idx], "propensity": prop, "acquisition": "gp_ucb"}


def strategy_almlbo(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs):
  """Ensemble RF+GP: uncertainty sampling warm-start, then UCB."""
  mask = _available_mask(landscape, pool, x_obs)
  ens = EnsembleSurrogate(n_estimators=20, gp_config=_gp_config(x_obs))
  ens.fit(x_obs, y_obs)
  mean, std = ens.predict(pool)
  warm = config.n_init + max(4, x_obs.shape[1])
  acq = std if cycle < warm else upper_confidence_bound(mean, std, beta=2.0)
  idx, prop = _pick_top(acq, mask, epsilon=0.05, rng=rng)
  return {"x": pool[idx], "propensity": prop, "acquisition": "almlbo"}


# Orthogonal to phase_boundary's true cut (x0=0.5). EXP-0009 used x0 historically.
# ACTIVE_PARTITION is mutated per run; MONDRIAN_PARTITION is the default name.
MONDRIAN_PARTITION = "x1_threshold"
ACTIVE_PARTITION = MONDRIAN_PARTITION
VALID_PARTITIONS = ("x0_threshold", "x1_threshold")


def set_mondrian_partition(name: str) -> str:
  """Select the deployable Mondrian axis for this process. Returns the active name."""
  global ACTIVE_PARTITION
  if name not in VALID_PARTITIONS:
    raise ValueError(f"unknown Mondrian partition {name!r}")
  ACTIVE_PARTITION = name
  return ACTIVE_PARTITION


def _learned_cell_fn(x_row: np.ndarray) -> int:
  """Deployable Mondrian cell from a candidate-observable threshold on x0 or x1."""
  row = np.atleast_1d(x_row)
  axis = 0 if ACTIVE_PARTITION == "x0_threshold" else 1
  return int(float(row[axis]) > 0.5)


def _global_cell_fn(x_row: np.ndarray) -> int:
  """Single-cell ablation: every query shares one Mondrian bin."""
  return 0


def _oracle_regime(landscape, x_row: np.ndarray) -> int:
  """Diagnostic oracle label; never used for fitting, calibration, or acquisition."""
  if hasattr(landscape, "regime"):
    return int(landscape.regime(np.atleast_2d(x_row))[0])
  return -1


def strategy_mondrian_cbo(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs):
  mask = _available_mask(landscape, pool, x_obs)
  n = len(y_obs)
  cal_idx = np.arange(max(1, n // 2), n)
  cal_x, cal_y = x_obs[cal_idx], y_obs[cal_idx]
  train_x, train_y = x_obs[: max(1, n // 2)], y_obs[: max(1, n // 2)]
  gp = GPRPosterior.fit(train_x, train_y, _gp_config(train_x))
  cal_mean, _ = gp.predict(cal_x)
  scores = nonconformity_abs_residual(cal_y, cal_mean)
  cal_cells = assign_cells(cal_x, _learned_cell_fn)
  qmap = mondrian_quantiles(scores, cal_cells, alpha=0.1, global_scores=scores, min_cell=2)
  mean, _ = gp.predict(pool)
  qcells = assign_cells(pool, _learned_cell_fn)
  lo, hi = mondrian_intervals(mean, qcells, qmap)
  width = hi - lo
  acq = conformal_width_acquisition(width, mean)
  idx, prop = _pick_top(acq, mask, epsilon=0.0, rng=rng)
  cell = int(_learned_cell_fn(pool[idx]))
  return {
      "x": pool[idx],
      "propensity": prop,
      "acquisition": "mondrian_cbo",
      "cell": cell,
      "interval_lo": float(lo[idx]),
      "interval_hi": float(hi[idx]),
      "set_size": float(width[idx]),
      "alpha_cell": 0.1,
      "extra": {
          "partition": ACTIVE_PARTITION,
          "oracle_regime": _oracle_regime(landscape, pool[idx]),
          "cal_size": int(len(cal_idx)),
          "mean_width": float(np.mean(width)),
      },
  }


# Module-level AMCP state keyed by seed for cycle updates
_AMCP_STATES: dict[int, AMCPState] = {}


def _make_amcp_strategy(
    *,
    use_cells: bool = True,
    adapt_alpha: bool = True,
    use_width: bool = True,
    name: str = "amcp_al",
):
  """AMCP-AL with optional ablations of cells, online alpha, or width acquisition."""

  def strategy(landscape, pool, x_obs, y_obs, y_true_obs, cycle, rng, config, logs):
    mask = _available_mask(landscape, pool, x_obs)
    state = _AMCP_STATES.setdefault(config.seed, AMCPState(alpha_global=0.1, use_fcs=False))
    cell_fn = _learned_cell_fn if use_cells else _global_cell_fn

    def fit_predict(x_tr, y_tr, x_te):
      return rf_predict(x_tr, y_tr, x_te)

    scores = cross_fitted_scores(x_obs, y_obs, fit_predict, n_folds=min(5, len(y_obs)))
    cal_cells = assign_cells(x_obs, cell_fn)
    mean = rf_predict(x_obs, y_obs, pool)
    uniform = 1.0 / len(pool)
    lo, hi, width, qmap = amcp_intervals(
        mean,
        pool,
        x_obs,
        y_obs,
        scores,
        cal_cells,
        cell_fn,
        state,
        cal_propensity=None,
        uniform_prob=uniform,
    )
    acq = conformal_width_acquisition(width, mean) if use_width else np.asarray(mean, dtype=float)
    idx, prop = _pick_top(acq, mask, epsilon=state.epsilon_mix, rng=rng)
    cell = int(cell_fn(pool[idx]))
    if logs and adapt_alpha:
      prev = logs[-1]
      if prev.interval_lo is not None and prev.interval_hi is not None:
        covered = prev.interval_lo <= prev.y <= prev.interval_hi
        state.update_after_reveal(prev.cell, covered)
    return {
        "x": pool[idx],
        "propensity": prop,
        "acquisition": name,
        "cell": cell,
        "interval_lo": float(lo[idx]),
        "interval_hi": float(hi[idx]),
        "set_size": float(width[idx]),
        "alpha_cell": state.alpha_for(cell),
        "extra": {
            "alpha_global": state.alpha_global,
            "partition": ACTIVE_PARTITION if use_cells else "global",
            "oracle_regime": _oracle_regime(landscape, pool[idx]),
            "amcp_use_cells": use_cells,
            "amcp_adapt_alpha": adapt_alpha,
            "amcp_use_width": use_width,
            "cal_size": int(len(y_obs)),
            "mean_width": float(np.mean(width)),
        },
    }

  strategy.__name__ = f"strategy_{name}"
  return strategy


strategy_amcp_al = _make_amcp_strategy()
strategy_amcp_al_nocells = _make_amcp_strategy(use_cells=False, name="amcp_al_nocells")
strategy_amcp_al_fixed_alpha = _make_amcp_strategy(adapt_alpha=False, name="amcp_al_fixed_alpha")
strategy_amcp_al_mean_only = _make_amcp_strategy(use_width=False, name="amcp_al_mean_only")


STRATEGIES = {
    "random": strategy_random,
    "sobol": strategy_sobol,
    "qmc_pool": strategy_qmc_pool,
    "maximin": strategy_maximin,
    "greedy_mean": strategy_greedy_mean,
    "gp_ei": strategy_gp_ei,
    "gp_ei_mle": strategy_gp_ei_mle,
    "greedy_mean_mle": strategy_greedy_mean_mle,
    "botorch_logei": strategy_botorch_logei,
    "gp_ucb": strategy_gp_ucb,
    "almlbo": strategy_almlbo,
    "mondrian_cbo": strategy_mondrian_cbo,
    "amcp_al": strategy_amcp_al,
    "amcp_al_nocells": strategy_amcp_al_nocells,
    "amcp_al_fixed_alpha": strategy_amcp_al_fixed_alpha,
    "amcp_al_mean_only": strategy_amcp_al_mean_only,
}
