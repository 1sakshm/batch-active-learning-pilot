import numpy as np
import pytest

import batch
from amcpal.materials.tabular import TabularPoolLandscape
from amcpal.metrics import auc_regret_seq

TABLES = ["pvlab_crossed_barrel", "pvlab_p3ht"]
METHODS = ["random", "top", "local_pen", "joint_ei"]


@pytest.fixture(scope="module")
def campaigns():
    return {(t, m): batch.run_batch(t, 2, m, 4, 100) for t in TABLES for m in METHODS}


def test_exact_budget_and_no_repeats(campaigns):
    for r in campaigns.values():
        everything = r["init_picks"] + r["picks"]
        assert len(r["picks"]) == 32 and len(r["curve"]) == 32
        assert len(set(everything)) == len(everything)


def test_methods_share_the_initial_design(campaigns):
    for t in TABLES:
        assert len({tuple(campaigns[t, m]["init_picks"]) for m in METHODS}) == 1
        assert campaigns[t, "top"]["init_picks"] == batch.run_original(t, 2, "random", 100)["init_picks"]


@pytest.mark.parametrize("table", TABLES)
@pytest.mark.parametrize("seed", [100, 117])
def test_all_rules_equal_the_original_at_q1(table, seed):
    ref = batch.run_original(table, 2, "botorch_logei", seed)
    assert ref["fallbacks"] == 0
    assert ref["auc_seq"] == pytest.approx(ref["original_auc_seq"], abs=1e-12)
    for rule in batch.RULES:
        got = batch.run_batch(table, 2, rule, 1, seed)
        assert got["picks"] == ref["picks"]
        assert got["auc_seq"] == ref["auc_seq"]


def test_random_draws_match_the_original_stream():
    for t in TABLES:
        ref = batch.run_original(t, 2, "random", 101)["picks"]
        assert batch.run_batch(t, 2, "random", 1, 101)["picks"] == ref
        assert batch.run_batch(t, 2, "random", 4, 101)["picks"] == ref


@pytest.mark.parametrize("rule", METHODS)
def test_unrevealed_responses_are_never_used(rule, monkeypatch, campaigns):
    """Scramble every response that is not measured by the end of round 3. Rounds 1-4 must not change."""
    ref = campaigns["pvlab_p3ht", rule]
    known = ref["init_picks"] + ref["picks"][:12]
    original = TabularPoolLandscape.__init__

    def scrambled(self, *a, **k):
        original(self, *a, **k)
        hidden = np.setdiff1d(np.arange(len(self._y)), known)
        self._y[hidden] = np.random.default_rng(0).permutation(self._y[hidden]) + 50.0

    monkeypatch.setattr(TabularPoolLandscape, "__init__", scrambled)
    got = batch.run_batch("pvlab_p3ht", 2, rule, 4, 100)
    assert got["picks"][:16] == ref["picks"][:16]
    if rule != "random":  # the scrambling does matter once round 4 has been measured
        assert got["picks"][16:] != ref["picks"][16:]


def test_round_end_regret():
    y = [0.0, 2.0, 5.0, 1.0, 8.0, 3.0, 10.0, 4.0]  # 2 initial points, 6 new ones
    np.testing.assert_allclose(batch.round_end_regret(y, 10, 10, 2, 3), [0.8, 0.8, 0.2, 0.2, 0.2, 0.0])
    assert np.trapezoid(batch.round_end_regret(y, 10, 10, 2, 1)) == pytest.approx(auc_regret_seq(y, 10, 10, 2))


def _toy(q_seed=0):
    rng = np.random.default_rng(q_seed)
    pool = rng.random((60, 2))
    y = -((pool - 0.6) ** 2).sum(1) + 0.01 * rng.normal(size=60)
    obs = np.arange(10)
    free = np.ones(60, bool)
    free[obs] = False
    return pool, free, batch.Surrogate(pool, pool[obs], y[obs], 1)


def test_top4_is_the_four_highest_scores():
    _, free, s = _toy()
    best = np.argsort(-np.where(free, s.logei, -np.inf))[:4]
    assert batch.pick_top(s, free, 4) == best.tolist()


def test_spreading_rules_against_direct_formulas():
    """Second pick checked against an independent calculation of each rule."""
    import torch
    from scipy.stats import norm

    pool, free, s = _toy()
    post = s.model.posterior(s.pool)
    mean = post.mean.detach().numpy().ravel()
    cov = post.mvn.covariance_matrix.detach().numpy()
    best = float(s.best)
    k = batch.pick_top(s, free, 1)[0]
    left = free.copy()
    left[k] = False

    # local penalisation: finite-difference gradient of the posterior mean
    f = lambda x: s.model.posterior(torch.as_tensor(x)).mean.detach().numpy().ravel()
    h = 1e-5
    grad = np.stack([(f(pool + h * e) - f(pool - h * e)) / (2 * h) for e in np.eye(2)], 1)
    lip = np.linalg.norm(grad, axis=1).max()
    pen = norm.cdf((lip * np.linalg.norm(pool - pool[k], axis=1) - best + mean[k]) / np.sqrt(cov[k, k]))
    score = np.where(left, np.exp(s.logei) * pen, -1)
    assert batch.pick_local_penalisation(s, free, 2) == [k, int(np.argmax(score))]

    # joint EI: plain Monte Carlo from the joint posterior, no smoothing. The pick must be close to the best.
    z = np.random.default_rng(1).normal(size=(200_000, 2))
    joint = np.full(len(pool), -np.inf)
    for i in np.flatnonzero(left):
        c = cov[np.ix_([k, i], [k, i])] + 1e-10 * np.eye(2)
        draws = mean[[k, i]] + z @ np.linalg.cholesky(c).T
        joint[i] = np.maximum(draws.max(1) - best, 0).mean()
    pick = batch.pick_joint_ei(s, free, 2)[1]
    assert joint[pick] >= 0.98 * joint.max()
