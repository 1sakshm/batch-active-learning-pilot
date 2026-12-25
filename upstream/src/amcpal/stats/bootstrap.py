"""Paired bootstrap and permutation utilities."""

from __future__ import annotations

import numpy as np


def paired_bootstrap_ci(
    diffs: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    statistic: str = "mean",
) -> tuple[float, float, float]:
    """Bootstrap CI for a paired difference (mean by default; median is secondary).

    The mean path is the published estimand: same RNG stream and reduction as before.
    """
    if statistic not in {"mean", "median"}:
        raise ValueError(f"statistic must be 'mean' or 'median', got {statistic!r}")
    rng = np.random.default_rng(seed)
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    reduce = np.mean if statistic == "mean" else np.median
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[b] = reduce(diffs[idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(reduce(diffs)), float(lo), float(hi)


def tie_aware_tests(diffs: np.ndarray, atol: float = 1e-12) -> dict:
    """Sign test and Wilcoxon on paired deltas; ties are counted, not hidden.

    For AUC regret, negative delta means the named method beats random.
    """
    d = np.asarray(diffs, dtype=float).ravel()
    n = int(len(d))
    n_better = int(np.sum(d < -atol))
    n_worse = int(np.sum(d > atol))
    n_tie = n - n_better - n_worse
    n_eff = n_better + n_worse
    sign_p = 1.0
    if n_eff > 0:
        from scipy.stats import binomtest

        sign_p = float(binomtest(n_better, n_eff, 0.5, alternative="two-sided").pvalue)
    wilcox_p = 1.0
    if n > 0 and np.any(np.abs(d) > atol):
        from scipy.stats import wilcoxon

        try:
            wilcox_p = float(wilcoxon(d, zero_method="pratt", alternative="two-sided").pvalue)
        except ValueError:
            wilcox_p = 1.0
    return {
        "n": n,
        "n_better": n_better,
        "n_worse": n_worse,
        "n_tie": n_tie,
        "tie_frac": float(n_tie / n) if n else 0.0,
        "sign_p": sign_p,
        "wilcox_p": wilcox_p,
    }
