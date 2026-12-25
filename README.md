# Batch active learning pilot

Does spreading out a batch of 4 experiments beat taking the 4 top-ranked candidates?

A small replay study on two measured materials tables. It first repeats published one-at-a-time results,
then asks whether spreading out a batch of 4 beats taking the 4 top-ranked candidates.
The plan was written before the batch runs: see `PLAN.md`.

## Short answer

- The published one-at-a-time results were reproduced exactly, seed by seed.
- **The hypothesis, as a general claim about spreading, was not supported. The result is mixed.**
  Joint EI beat top-4 clearly in 2 of 4 settings. Local penalisation did not beat top-4 in any.
- All batch rules still beat random search in all 4 settings.

![Each method compared with random search](results/figure.png)

## What was done

- Tables: Crossed barrel (4 inputs, 600 conditions) and P3HT/CNT (5 inputs, 178 conditions).
- 64 paired seeds, 32 new experiments, starting data of 2 or 4 points per input (2d, 4d).
- One at a time (q = 1): random and BoTorch LogEI, using the original code unchanged.
- Batches of 4 (q = 4): random, top-4, local penalisation and joint EI. All use the same model, refitted after each round.
- Score: regret (gap to the best value in the table, divided by the table's range) summed over the 32 experiments.
  Lower is better. Within a batch, the best value is updated only when the round ends, for every method.
- Brackets are 95% paired bootstrap intervals.

## Results

### 1. Reproduction (LogEI minus random, q = 1)

| Table | Start | Archive | This pilot | Seeds that match |
|---|---|---|---|---|
| Crossed barrel | 2d | -1.48 [-2.11, -0.78] | -1.48 [-2.11, -0.78] | 64 of 64 |
| Crossed barrel | 4d | -1.74 [-2.42, -1.09] | -1.74 [-2.42, -1.09] | 64 of 64 |
| P3HT/CNT | 2d | -2.32 [-3.24, -1.48] | -2.32 [-3.24, -1.48] | 64 of 64 |
| P3HT/CNT | 4d | -3.41 [-4.15, -2.73] | -3.41 [-4.15, -2.73] | 64 of 64 |

The random runs also match for every seed.

### 2. Batches of 4 minus random at the same batch size

| Table | Start | Top-4 | Local penalisation | Joint EI |
|---|---|---|---|---|
| Crossed barrel | 2d | -0.91 [-1.64, -0.18] | -0.76 [-1.46, -0.02] | -1.65 [-2.36, -0.90] |
| Crossed barrel | 4d | -1.26 [-1.95, -0.52] | -1.41 [-2.10, -0.66] | -1.55 [-2.31, -0.75] |
| P3HT/CNT | 2d | -1.39 [-2.25, -0.55] | -1.66 [-2.44, -0.90] | -1.86 [-2.67, -1.08] |
| P3HT/CNT | 4d | -2.83 [-3.53, -2.14] | -2.81 [-3.45, -2.20] | -3.41 [-4.09, -2.76] |

### 3. Main comparison: spreading rule minus top-4

| Table | Start | Local penalisation | Holm p | Joint EI | Holm p |
|---|---|---|---|---|---|
| Crossed barrel | 2d | +0.15 [-0.18, +0.45] | 1.00 | **-0.74 [-1.31, -0.11]** | 0.012 |
| Crossed barrel | 4d | -0.15 [-0.41, +0.09] | 1.00 | -0.29 [-0.81, +0.25] | 1.00 |
| P3HT/CNT | 2d | -0.28 [-0.65, +0.07] | 1.00 | -0.48 [-1.04, +0.11] | 0.10 |
| P3HT/CNT | 4d | +0.02 [-0.31, +0.30] | 0.012, against | **-0.59 [-0.87, -0.31]** | <0.001 |

The p-values are Wilcoxon tests, corrected for making 8 comparisons. The intervals are not corrected.

In the last row, local penalisation was slightly worse than top-4 on 41 seeds and better on 13, but the few gains
were larger, so the mean is near zero. The test and the interval therefore disagree. The plan said "supported" needs
no significant result against spreading, so this counts against the hypothesis.

Final regret after 32 experiments gives a similar picture. Joint EI beat top-4 at both starts on P3HT/CNT
(-0.040 and -0.038). On Crossed barrel the gains were smaller and not significant after correction.
Local penalisation was worse than top-4 on P3HT/CNT at 4d (+0.018 [+0.008, +0.029]).
Updating the best value after every experiment instead of every round led to the same reading for joint EI
(`results/sensitivity_each_*.csv`).

### 4. How similar are the batches?

Mean distance between the 4 candidates in a batch (inputs scaled 0 to 1):

| Table | Start | Top-4 | Local penalisation | Joint EI | Random |
|---|---|---|---|---|---|
| Crossed barrel | 2d | 0.50 | 0.58 | 0.69 | 0.97 |
| Crossed barrel | 4d | 0.55 | 0.62 | 0.68 | 0.97 |
| P3HT/CNT | 2d | 0.39 | 0.63 | 0.52 | 0.62 |
| P3HT/CNT | 4d | 0.38 | 0.65 | 0.49 | 0.60 |

Top-4 batches are closer together than the others, but they are not near-identical as a whole. About 45-63% of them
contain at least one pair no further apart than typical neighbours in the table.
On P3HT/CNT local penalisation spread its batches the most and still did not beat top-4. So distance alone does not
explain which rule works.

### 5. Cost of batching

Compared with LogEI one at a time, top-4 had 0.67 to 1.62 more summed regret and joint EI 0.14 to 1.14 more.
Part of this comes from the scoring, because results count only at the end of a round. Random search, which picks the
same experiments either way, also rises by 0.18 to 0.69.

The figure at the top shows each method against random. Overlapping bars there do not test one batch rule against
another; section 3 does that.

## Limitations

- Two tables and one batch size. This cannot give a general rule. Batches of 2 and 8 were not tested.
- This replays measured data. Only conditions already in the tables can be chosen.
- The authors note that four of the five source tables were partly collected with model guidance, so good regions may be over-sampled.
- The 64 seeds change the starting data and noise, not the material. The intervals do not cover other materials.
- Local penalisation was adapted to a fixed list of candidates, with standard choices for its two constants and no tuning.
  Another version could behave differently. It changed few first-round picks on Crossed barrel (about 0.2 to 0.6 of 4).
- Joint EI is a greedy approximation using 512 random samples. A check added later (`check_joint_ei.py`) found that its
  sampled score chose the same first candidate as the exact formula in all 256 starting states.
- As in the original code, the noise stream restarts after the starting data. This was kept for a fair comparison.

## Run it again

Python 3.11. From this folder:

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    .venv\Scripts\python reproduce.py

The last line is the one command. It reuses finished pieces in `results/chunks`; delete that folder to run everything
from the start (about half an hour on 8 cores).

## Files

- `PLAN.md`: plan and deviations. `results/PLAN_as_locked.md`: the plan when the batch runs started.
- `batch.py`: batch rules and scoring. `run.py`: runner. `analyse.py`: tables and figure. `test_pilot.py`: tests.
- `archived_per_seed.csv`: the authors' published per-seed numbers used for comparison.
- `results/`: all tables (`summary.txt` has them in one place) and the figure as PDF and PNG.
- `requirements.txt`: exact library versions, the same as the paper where it lists them.

## Credit

The method, campaign code and one-at-a-time results are by Guillaume Lambard and S. Joshi, "Knowing when active learning
helps", Zenodo, 2026, https://doi.org/10.5281/zenodo.22789941 (MIT licence). `upstream/` holds an unmodified copy of
their package with its licence, and the model fit in `batch.py` follows their code.
The tables come from the PV-Lab benchmarking set (MIT licence): Q. Liang et al., npj Computational Materials 7, 188 (2021).
Local penalisation: J. Gonzalez et al., arXiv:1505.08052. Joint EI: BoTorch. This pilot is not endorsed by these authors.

New code in this repository is under the MIT licence (`LICENSE`). `upstream/` keeps its own licence and notice.
