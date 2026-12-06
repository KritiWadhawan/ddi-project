"""Task 1: per-class F1 difference (GNN - RF) against training frequency, tau=0.

Per class: averaged over the seeds where it occurs in test. Classes with no test examples
are dropped per seed; seeds with train_frac=0 cannot go on a log axis and are reported.
"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.stats import spearmanr

R = Path(__file__).resolve().parent.parent / "results"
g, r = pd.read_csv(R / "per_class_f1.csv"), pd.read_csv(R / "per_class_f1_rf.csv")
k = ["split", "seed", "class"]
m = g.merge(r, on=k, suffixes=("", "_rf"), validate="one_to_one")
assert len(m) == len(g) == len(r)
assert (m.test_support == m.test_support_rf).all() and np.allclose(m.train_frac, m.train_frac_rf)
m["diff"] = m.f1 - m.f1_rf
m = m[m.test_support > 0]
names = [("transductive", "Familiar drugs (1 run)"), ("S2", "1 new drug (S2, 5 runs)"),
         ("S1", "2 new drugs (S1, 5 runs)")]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True, sharex=True)
tables = []
for ax, (s, title) in zip(axes, names):
    d = m[m.split == s]
    print(f"\n== {s}: class-runs {len(d)}, of which zero train_frac {(d.train_frac == 0).sum()} "
          f"(mean diff there {d[d.train_frac == 0]['diff'].mean():+.3f})")
    d = d[d.train_frac > 0]
    per_seed = [spearmanr(x.train_frac, x["diff"]).statistic for _, x in d.groupby("seed")]
    c = d.groupby("class")[["train_frac", "diff", "test_support", "f1", "f1_rf"]].mean().reset_index()
    rho = spearmanr(c.train_frac, c["diff"])
    x = np.log10(c.train_frac)
    slope = np.polyfit(x, c["diff"], 1, w=np.sqrt(c.test_support))[0]
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(5000):
        i = rng.integers(0, len(c), len(c))
        boot.append(np.polyfit(x.iloc[i], c["diff"].iloc[i], 1, w=np.sqrt(c.test_support.iloc[i]))[0])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"classes {len(c)}  spearman {rho.statistic:+.3f} (p={rho.pvalue:.3g})  per-seed {np.round(per_seed, 2)}")
    print(f"support-weighted slope per 10x frequency {slope:+.3f}  bootstrap95 [{lo:+.3f}, {hi:+.3f}]")
    c["group"] = pd.qcut(c.train_frac.rank(method="first"), 3, labels=["rare", "middle", "common"])
    for grp, x2 in c.groupby("group", observed=True):
        w = x2.test_support
        print(f"  {grp:6s} n={len(x2)} meandiff {x2['diff'].mean():+.3f} weighted {np.average(x2['diff'], weights=w):+.3f}"
              f"  gnn {x2.f1.mean():.3f} rf {x2.f1_rf.mean():.3f}")
    tables.append(c.assign(split=s))
    ax.scatter(c.train_frac, c["diff"], s=8 + 6 * np.sqrt(c.test_support) ** 0.9, alpha=.55)
    xs = np.linspace(x.min(), x.max(), 50)
    a, b = np.polyfit(x, c["diff"], 1, w=np.sqrt(c.test_support))
    ax.plot(10 ** xs, a * xs + b, color="black", lw=1.5)
    ax.axhline(0, color="grey", ls="--", lw=1)
    ax.set_xscale("log"); ax.set_title(title); ax.set_xlabel("Share of training pairs (log scale)")
axes[0].set_ylabel("F1 difference (GNN - Random Forest)")
fig.suptitle("Above 0: GNN better. Bigger dots: more test examples. Line: test-count-weighted trend.", fontsize=10)
fig.tight_layout()
fig.savefig(R / "per_class_gap.png", dpi=160)
pd.concat(tables).to_csv(R / "per_class_gap.csv", index=False)
