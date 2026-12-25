"""Extra check, added after seeing the results: does the Monte Carlo qLogEI score rank candidates like exact LogEI?

If it did not, joint EI could differ from top-4 for reasons unrelated to batching. Uses the first round of each campaign.
"""

import batch
import numpy as np
import torch
from scipy.stats import spearmanr

for table in ("pvlab_crossed_barrel", "pvlab_p3ht"):
    for mult in (2, 4):
        same, near, rho = [], [], []
        for seed in range(100, 164):
            land, cfg, (pool, x, y, _) = batch.setup(table, mult, seed)
            s = batch.Surrogate(pool, x, y, seed * 1009 + cfg.n_init)
            free = batch._available_mask(land, pool, x)
            sampler = batch.SobolQMCNormalSampler(torch.Size([batch.MC_SAMPLES]), seed=s.seed)
            with torch.no_grad():
                mc = batch.qLogExpectedImprovement(s.model, best_f=s.best, sampler=sampler)(s.pool.unsqueeze(1)).numpy()
            pick, best = batch._argmax(mc, free), batch._argmax(s.logei, free)
            same.append(pick == best)
            near.append(np.exp(s.logei[pick] - s.logei[best]))
            rho.append(spearmanr(mc[free], s.logei[free])[0])
        print(f"{table} {mult}d: same first pick {np.mean(same):.2f}, exact EI of MC pick / best EI: "
              f"mean {np.mean(near):.3f} min {np.min(near):.3f}, rank correlation {np.mean(rho):.3f}", flush=True)
