"""Batch (q >= 1) campaigns on a discrete pool, built on the unmodified code of Lambard and Joshi.

The GP fit follows strategy_botorch_logei in upstream/src/amcpal/strategies/baselines.py (MIT licence, upstream/LICENSE).
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "upstream" / "src"))

import torch
from amcpal.benchmarks.base import normalised_simple_regret
from amcpal.campaign import build_paired_setup, observe, run_campaign
from amcpal.materials.tabular import TabularPoolLandscape
from amcpal.metrics import auc_regret_seq
from amcpal.strategies.baselines import STRATEGIES, _available_mask
from amcpal.types import CampaignConfig
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood

torch.set_num_threads(1)
BUDGET = 32
MC_SAMPLES = 512


class Surrogate:
    """The original GP fit and analytic LogEI, kept so that a batch rule can query the same model again."""

    def __init__(self, pool, x_obs, y_obs, fit_seed):
        x = torch.as_tensor(np.atleast_2d(x_obs), dtype=torch.double)
        y = torch.as_tensor(np.asarray(y_obs, dtype=float).ravel(), dtype=torch.double).unsqueeze(-1)
        y_n = (y - y.mean()) / y.std().clamp_min(1e-6)
        torch.manual_seed(fit_seed)
        self.model = SingleTaskGP(x, y_n)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(self.model.likelihood, self.model))
        self.model.eval()
        self.best = y_n.max()
        self.seed = fit_seed
        self.pool = torch.as_tensor(np.atleast_2d(pool), dtype=torch.double)
        with torch.no_grad():
            acq = LogExpectedImprovement(self.model, best_f=self.best)(self.pool.unsqueeze(1))
        self.logei = acq.reshape(-1).numpy().astype(float)


def _argmax(score, free):
    """Highest score among free candidates; ties go to the lowest index, as in the original."""
    idx = np.flatnonzero(free)
    return int(idx[int(np.argmax(score[idx]))])


def pick_top(s, free, q):
    free, picks = free.copy(), []
    for _ in range(q):
        picks.append(_argmax(s.logei, free))
        free[picks[-1]] = False
    return picks


def pick_local_penalisation(s, free, q):
    free, score, picks = free.copy(), s.logei.copy(), []
    if q > 1:
        x = s.pool.clone().requires_grad_(True)
        post = s.model.posterior(x.unsqueeze(1))
        grad = torch.autograd.grad(post.mean.sum(), x)[0]
        lip = float(grad.norm(dim=-1).max())
        lip = 10.0 if lip < 1e-7 else lip
        mean = post.mean.detach().reshape(-1)
        sd = post.variance.detach().reshape(-1).clamp_min(1e-16).sqrt()
    for j in range(q):
        picks.append(_argmax(score, free))
        free[picks[-1]] = False
        if j < q - 1:
            k = picks[-1]
            dist = (s.pool - s.pool[k]).norm(dim=-1)
            score = score + torch.special.log_ndtr((lip * dist - s.best + mean[k]) / sd[k]).numpy()
    return picks


def pick_joint_ei(s, free, q):
    free, picks = free.copy(), [_argmax(s.logei, free)]
    free[picks[-1]] = False
    for _ in range(q - 1):
        sampler = SobolQMCNormalSampler(torch.Size([MC_SAMPLES]), seed=s.seed)
        acq = qLogExpectedImprovement(s.model, best_f=s.best, sampler=sampler, X_pending=s.pool[picks])
        with torch.no_grad():
            score = acq(s.pool.unsqueeze(1)).numpy()
        picks.append(_argmax(score, free))
        free[picks[-1]] = False
    return picks


RULES = {"top": pick_top, "local_pen": pick_local_penalisation, "joint_ei": pick_joint_ei}


def choose(rule, pool, free, x_obs, y_obs, q, rng, fit_seed):
    """Pick q pool rows. Only measured data are passed in; no table response is available here."""
    if rule == "random":
        free, picks = free.copy(), []
        for _ in range(q):
            picks.append(int(rng.choice(np.flatnonzero(free))))
            free[picks[-1]] = False
        return picks
    return RULES[rule](Surrogate(pool, x_obs, y_obs, fit_seed), free, q)


def round_end_regret(y_true, opt, span, n_init, q):
    """Regret after each new experiment, with the incumbent updated only when a round ends."""
    r = np.asarray(normalised_simple_regret(np.asarray(y_true, dtype=float), opt, span))
    pos = np.arange(1, len(r) - n_init + 1)
    return r[n_init - 1 + (pos // q) * q]


def summarise(land, pool, y_true, picks, n_init, q):
    y_pool = land.true_response(pool)
    opt, span = land.optimum_value(), float(y_pool.max() - y_pool.min())
    curve = round_end_regret(y_true, opt, span, n_init, q)
    out = {
        "auc_seq": float(np.trapezoid(curve)),
        "auc_seq_each": auc_regret_seq(np.asarray(y_true), opt, span, n_init),
        "final_regret": float(curve[-1]),
        "curve": curve.tolist(),
        "picks": [int(p) for p in picks],
    }
    if q > 1:
        i, j = np.triu_indices(q, 1)
        d = [np.linalg.norm(pool[b][i] - pool[b][j], axis=1) for b in np.reshape(picks, (-1, q))]
        out["batch_mean_dist"] = [float(v.mean()) for v in d]
        out["batch_min_dist"] = [float(v.min()) for v in d]
    return out


def setup(dataset, init_mult, seed):
    land = TabularPoolLandscape(dataset)
    n_init = init_mult * land.dim
    cfg = CampaignConfig(seed=seed, n_init=n_init, budget=n_init + BUDGET)
    return land, cfg, build_paired_setup(land, land.n_unique, cfg)


def run_batch(dataset, init_mult, rule, q, seed):
    land, cfg, (pool, x_obs, y_obs, y_true) = setup(dataset, init_mult, seed)
    init_picks = [int(i) for i in land._row_index(x_obs)]
    acq_rng, noise_rng = np.random.default_rng(seed), np.random.default_rng(seed + 10007)
    picks = []
    for cycle in range(cfg.n_init, cfg.budget, q):
        free = _available_mask(land, pool, x_obs)
        batch = choose(rule, pool, free, x_obs, y_obs, q, acq_rng, seed * 1009 + cycle)
        new = [observe(land, pool[k], noise_rng, 0.0) for k in batch]  # results arrive after the whole round
        x_obs = np.vstack([x_obs, pool[batch]])
        y_obs = np.append(y_obs, [n[0] for n in new])
        y_true = np.append(y_true, [n[1] for n in new])
        picks += batch
    return {"seed": seed, "init_picks": init_picks, **summarise(land, pool, y_true, picks, cfg.n_init, q)}


def run_original(dataset, init_mult, method, seed):
    """One-at-a-time campaign with the original, unmodified loop and strategy."""
    land, cfg, (pool, x0, y0, t0) = setup(dataset, init_mult, seed)
    res = run_campaign(STRATEGIES[method], land, pool, x0, y0, t0, cfg)
    picks = [int(i) for i in land._row_index(res.xs)]
    out = {"seed": seed, "init_picks": picks[: cfg.n_init]}
    out.update(summarise(land, pool, res.y_trues, picks[cfg.n_init :], cfg.n_init, 1))
    out["original_auc_seq"] = res.metrics["auc_regret_seq"]
    out["original_final_regret"] = res.metrics["terminal_regret"]
    out["fallbacks"] = sum(lg.acquisition != method for lg in res.logs)
    return out
