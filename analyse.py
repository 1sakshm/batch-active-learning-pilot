"""Turn the saved chunks into CSV tables, one figure and results/summary.txt."""

import csv
import json
from pathlib import Path

import batch  # noqa: F401  (adds upstream/src to the path)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from amcpal.materials.tabular import TabularPoolLandscape
from amcpal.stats.bootstrap import paired_bootstrap_ci, tie_aware_tests

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
TABLE = {"pvlab_crossed_barrel": "Crossed barrel", "pvlab_p3ht": "P3HT/CNT"}
CELLS = [(d, k) for d in TABLE for k in ("2d", "4d")]
RULES = ["top", "local_pen", "joint_ei"]


def load():
    rows, batches = [], []
    for p in sorted((OUT / "chunks").glob("*.json")):
        c = json.loads(p.read_text())
        key = {"dataset": c["dataset"], "init": f"{c['init_mult']}d", "method": c["method"], "q": c["q"]}
        for r in c["rows"]:
            rows.append({**key, "seed": r["seed"], "auc_seq": r["auc_seq"], "auc_seq_each": r["auc_seq_each"],
                         "final_regret": r["final_regret"], "fallbacks": r.get("fallbacks", 0),
                         "picks": " ".join(map(str, r["picks"]))})
            for i, (m, lo) in enumerate(zip(r.get("batch_mean_dist", []), r.get("batch_min_dist", []))):
                batches.append({**key, "seed": r["seed"], "round": i + 1, "mean_dist": m, "min_dist": lo})
    df = pd.DataFrame(rows).sort_values(["dataset", "init", "q", "method", "seed"])
    n = df.groupby(["dataset", "init", "method", "q"]).seed.nunique()
    assert len(n) == 24 and (n == 64).all(), n
    return df, pd.DataFrame(batches)


def series(df, d, k, method, q, col):
    s = df[(df.dataset == d) & (df.init == k) & (df.method == method) & (df.q == q)].set_index("seed")[col]
    return s.sort_index()


def contrast(a, b):
    diff = (a - b).to_numpy()
    mean, lo, hi = paired_bootstrap_ci(diff)
    t = tie_aware_tests(diff)
    return {"mean_diff": mean, "ci_lo": lo, "ci_hi": hi, "n": len(diff), "better": t["n_better"],
            "worse": t["n_worse"], "tied": t["n_tie"], "wilcoxon_p": t["wilcox_p"]}


def holm(p):
    p = np.asarray(p, float)
    order, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        out[j] = run
    return out


def reproduction(df):
    ref = pd.read_csv(ROOT / "archived_per_seed.csv")
    cells, seeds = [], []
    for d, k in CELLS:
        a, r = {}, {}
        for m in ("random", "botorch_logei"):
            for col in ("auc_seq", "final_regret"):
                a[m, col] = ref[(ref.dataset == d) & (ref.init == k) & (ref.method == m)].set_index("seed")[col].sort_index()
                r[m, col] = series(df, d, k, m, 1, col)
                assert list(a[m, col].index) == list(r[m, col].index)
            for s in a[m, "auc_seq"].index:
                seeds.append({"dataset": d, "init": k, "method": m, "seed": s, "archived_auc_seq": a[m, "auc_seq"][s],
                              "reproduced_auc_seq": r[m, "auc_seq"][s]})
        x = contrast(a["botorch_logei", "auc_seq"], a["random", "auc_seq"])
        y = contrast(r["botorch_logei", "auc_seq"], r["random", "auc_seq"])
        dev = {m: (a[m, "auc_seq"] - r[m, "auc_seq"]).abs() for m in ("random", "botorch_logei")}
        cells.append({"dataset": d, "init": k, "archived": x["mean_diff"], "arch_lo": x["ci_lo"], "arch_hi": x["ci_hi"],
                      "reproduced": y["mean_diff"], "rep_lo": y["ci_lo"], "rep_hi": y["ci_hi"],
                      "random_same_seeds": int((dev["random"] < 1e-9).sum()),
                      "logei_same_seeds": int((dev["botorch_logei"] < 1e-9).sum()),
                      "logei_mean_abs_diff": dev["botorch_logei"].mean(), "logei_max_abs_diff": dev["botorch_logei"].max()})
    pd.DataFrame(seeds).to_csv(OUT / "reproduction_per_seed.csv", index=False)
    return pd.DataFrame(cells)


def comparisons(df, col):
    vs_random, primary, q_cost = [], [], []
    for d, k in CELLS:
        key = {"dataset": d, "init": k}
        g = lambda m, q: series(df, d, k, m, q, col)
        vs_random.append({**key, "method": "logei", "q": 1, "mean": g("botorch_logei", 1).mean(),
                          "random_mean": g("random", 1).mean(), **contrast(g("botorch_logei", 1), g("random", 1))})
        for m in RULES:
            vs_random.append({**key, "method": m, "q": 4, "mean": g(m, 4).mean(), "random_mean": g("random", 4).mean(),
                              **contrast(g(m, 4), g("random", 4))})
            q_cost.append({**key, "method": m, **contrast(g(m, 4), g("botorch_logei", 1))})
        q_cost.append({**key, "method": "random", **contrast(g("random", 4), g("random", 1))})
        for m in RULES[1:]:
            primary.append({**key, "contrast": f"{m} - top", "sd_diff": (g(m, 4) - g("top", 4)).std(),
                            **contrast(g(m, 4), g("top", 4))})
    primary = pd.DataFrame(primary)
    primary["holm_p"] = holm(primary.wilcoxon_p)
    return pd.DataFrame(vs_random), primary, pd.DataFrame(q_cost)


def similarity(b):
    rows = []
    for d, k in CELLS:
        x = TabularPoolLandscape(d).candidate_pool()
        dist = np.linalg.norm(x[:, None] - x[None], axis=-1)
        nn = np.median(np.where(np.eye(len(x), dtype=bool), np.inf, dist).min(1))
        for m in ["random"] + RULES:
            s = b[(b.dataset == d) & (b.init == k) & (b.method == m)]
            per_seed = s.groupby("seed").mean_dist.mean().to_numpy()
            mean, lo, hi = paired_bootstrap_ci(per_seed)
            rows.append({"dataset": d, "init": k, "method": m, "mean_pairwise_dist": mean, "ci_lo": lo, "ci_hi": hi,
                         "first_round": s[s["round"] == 1].mean_dist.mean(), "last_round": s[s["round"] == 8].mean_dist.mean(),
                         "min_pairwise_dist": s.min_dist.mean(), "pool_median_nearest_neighbour": nn,
                         "share_batches_with_neighbour_pair": (s.min_dist <= nn + 1e-9).mean()})
    return pd.DataFrame(rows)


def overlap(df):
    """How many of the 32 picks two rules share (same seed), and how many of the 4 first-round picks."""
    rows = []
    for d, k in CELLS:
        top = series(df, d, k, "top", 4, "picks").str.split()
        for m in RULES[1:]:
            o = series(df, d, k, m, 4, "picks").str.split()
            rows.append({"dataset": d, "init": k, "pair": f"{m} vs top",
                         "shared_first_batch_of_4": np.mean([len(set(a[:4]) & set(b[:4])) for a, b in zip(top, o)]),
                         "shared_of_32": np.mean([len(set(a) & set(b)) for a, b in zip(top, o)])})
    return pd.DataFrame(rows)


def figure(vs):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "Times New Roman"],
                         "mathtext.fontset": "cm", "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6})
    labels = [("logei", 1, "One at a time (LogEI)"), ("top", 4, "Batch of 4: top-ranked"),
              ("local_pen", 4, "Batch of 4: local penalisation"), ("joint_ei", 4, "Batch of 4: joint EI")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 1.85), sharey=True, sharex=True, layout="constrained")
    for ax, d in zip(axes, TABLE):
        ax.axvline(0, color="0.55", lw=0.8)
        for k, dy, face, col in (("2d", -0.15, "black", "black"), ("4d", 0.15, "white", "0.35")):
            for i, (m, q, _) in enumerate(labels):
                r = vs[(vs.dataset == d) & (vs.init == k) & (vs.method == m) & (vs.q == q)].iloc[0]
                ax.plot([r.ci_lo, r.ci_hi], [i + dy] * 2, color=col, lw=1.1, solid_capstyle="butt", zorder=2)
                ax.plot(r.mean_diff, i + dy, "o", ms=4.6, mfc=face, mec=col, mew=1.0, zorder=3,
                        label=f"{k[0]} starting points per input" if i == 0 else None)
        ax.set_title(TABLE[d], fontsize=8.5)
        ax.set_yticks(range(4), [t for *_, t in labels])
        ax.set_ylim(3.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", width=0.6, length=2.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.supxlabel("Summed regret minus random search at the same batch size (left of 0 is better)", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2, frameon=False, fontsize=8, handletextpad=0.3)
    fig.savefig(OUT / "figure.pdf")
    fig.savefig(OUT / "figure.png", dpi=300)


def main():
    df, b = load()
    rep = reproduction(df)
    vs, primary, q_cost = comparisons(df, "auc_seq")
    vs_e, primary_e, _ = comparisons(df, "auc_seq_each")
    vs_f, primary_f, _ = comparisons(df, "final_regret")
    tables = {"reproduction": rep, "auc_vs_random": vs, "primary_contrasts": primary, "auc_q4_minus_q1": q_cost,
              "sensitivity_each_vs_random": vs_e, "sensitivity_each_contrasts": primary_e,
              "final_regret_vs_random": vs_f, "final_regret_contrasts": primary_f,
              "batch_similarity": similarity(b), "pick_overlap": overlap(df)}
    df.to_csv(OUT / "per_seed.csv", index=False)
    b.to_csv(OUT / "per_batch_distance.csv", index=False)
    text = [f"original-code fallbacks: {int(df.fallbacks.sum())}"]
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", index=False, quoting=csv.QUOTE_MINIMAL)
        text.append(f"\n== {name} ==\n" + t.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    (OUT / "summary.txt").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    figure(vs)


if __name__ == "__main__":
    main()
