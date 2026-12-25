# Pilot plan

Written before any batch (q = 4) campaign was run. Changes made later are listed at the end, not edited in.

## Question
With batches of 4 and a fixed total of 32 new experiments, does spreading out the batch
beat taking the four top-ranked candidates?

## Data
Crossed barrel (d = 4, 600 conditions) and P3HT/CNT (d = 5, 178 conditions), taken unchanged from
Lambard and Joshi (doi:10.5281/zenodo.22789941). The table is the candidate pool. The true response is the
replicate mean. Each observation adds normal noise with the pooled replicate SD. Inputs are scaled to 0-1.

## Fixed settings
- Seeds 100-163 (64 paired seeds). Starting data n_init = 2d and 4d (shared Sobol points snapped to the pool).
- 32 new experiments, no repeats: q = 1 gives 32 rounds, q = 4 gives 8 rounds.
- Same random streams as the original code, so all methods share starting data and noise at each position.
- Surrogate for all model-guided methods: the original BoTorch SingleTaskGP with default settings, refitted once
  per round. No setting will be tuned.

## Part 1: reproduction (q = 1)
Random and BoTorch LogEI, run with the original, unmodified functions. Compared with the archive seed by seed.
Any mismatch is reported with its size.

## Part 2: batch rules (q = 4)
1. Random: 4 uniform draws.
2. Top-4: the 4 unused candidates with the highest analytic LogEI.
3. Local penalisation (Gonzalez et al., arXiv:1505.08052), discrete version. Pick the best LogEI candidate, then
   add the log penaliser log Phi((L*dist - M + mean(xj)) / sd(xj)) for each picked xj and pick again.
   L = largest gradient norm of the posterior mean over the pool (10 if it is below 1e-7).
   M = best observed value, the same incumbent as LogEI. Outputs are standardised.
4. Joint EI: greedy. The first pick uses exact analytic LogEI. Picks 2-4 maximise BoTorch qLogEI over the pool with
   the earlier picks as pending points (512 Sobol samples, library default smoothing).
All three model rules make the same choice at q = 1. This is tested.
The model sees results only after the whole round. A failed model fit stops the run; there is no silent fallback.

## Measures
- Regret = (table maximum - best true value so far) / table range.
- AUC_seq = trapezoid sum of regret over the 32 new experiments, as in the original. Lower is better.
- Within a batch the best value is updated only when the round ends. This applies to every method, random included.
  With q = 1 it equals the original definition.
- Sensitivity check: the same sum with the best value updated after each experiment in pick order.
- Final regret after 32 experiments, which does not depend on that choice.
- Batch similarity: mean and minimum pairwise distance inside a batch, in 0-1 scaled inputs.

## Comparisons
- Primary: AUC_seq(spreading rule) - AUC_seq(top-4), paired by seed. 2 rules x 2 tables x 2 n_init = 8 contrasts.
- Secondary: each method - random at the same q; final regret; q = 4 against q = 1; batch similarity.
- 95% paired percentile bootstrap intervals, 2000 resamples, using the original function.
- Because there are 8 primary contrasts, Wilcoxon signed-rank p-values with Holm correction are also given.

## Decision rule
- Supported: at least one spreading rule has a Holm-adjusted p < 0.05 in its favour on BOTH tables, and no primary
  contrast is significant the other way.
- Opposite: at least one contrast is significant in favour of top-4 and none in favour of spreading.
- Otherwise: not supported by this pilot. It is called inconclusive when the intervals still allow a useful gain
  (more than 0.5 AUC units, about 15-35% of the published gains over random in these four cells).
- The reasoning behind the hypothesis also fails if top-4 batches are not clearly closer together than spread batches.

## Not covered
q = 2 and 8, the synthetic landscapes and the other three tables. Two tables cannot give a general rule.

## Deviations
(none at the time of writing; the version in force when the batch runs started is results/PLAN_as_locked.md)

Added after the runs:
- No change to datasets, methods, settings, seeds, measures or comparisons.
- The unit tests ran 8 full q = 4 campaigns (seed 100) and some at seeds 100, 101 and 117 before the main batch run.
  Only pass or fail was looked at.
- The decision rule did not foresee a contrast whose mean is near zero but whose Wilcoxon test is significant.
  This happened once (local penalisation, P3HT/CNT, 4d). The rule was applied as written.
- Extra, not planned: check_joint_ei.py, and the count of picks shared between rules (results/pick_overlap.csv).
