"""Paired tests on the five drug partitions, S1 and S2, prior-adjusted both models.

Reports the confidence interval as the headline rather than p, because with five
partitions the interesting quantity is what the study can and cannot rule out.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

R = Path(r"C:\Users\RAHUL\Desktop\ddi project\results")
COL = "test_macro_f1_occurring"


def paired(name, gnn, rf):
    gnn, rf = np.asarray(gnn, float), np.asarray(rf, float)
    d = gnn - rf
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    lo, hi = mean - tcrit * se, mean + tcrit * se
    t, p = stats.ttest_rel(gnn, rf)
    try:
        w, pw = stats.wilcoxon(gnn, rf)
    except ValueError:
        w, pw = float("nan"), float("nan")

    rng = np.random.default_rng(0)
    boot = np.array([rng.choice(d, n, replace=True).mean() for _ in range(20000)])
    blo, bhi = np.percentile(boot, [2.5, 97.5])

    # smallest true difference this design could detect at 80% power, 2-sided 0.05
    mde = (stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1)) * se

    print(f"\n=== {name} (n = {n} partitions) ===")
    print(f"  GNN mean      {gnn.mean():.4f}  (sd {gnn.std(ddof=1):.4f})")
    print(f"  RF  mean      {rf.mean():.4f}  (sd {rf.std(ddof=1):.4f})")
    print(f"  paired diff   {mean:+.4f}  (sd {sd:.4f})")
    print(f"  per partition {np.round(d, 4)}")
    print(f"  GNN ahead on  {(d > 0).sum()}/{n}")
    print(f"  95% CI (t)    [{lo:+.4f}, {hi:+.4f}]")
    print(f"  95% CI (boot) [{blo:+.4f}, {bhi:+.4f}]")
    print(f"  paired t      t = {t:+.3f}, p = {p:.3f}")
    print(f"  Wilcoxon      W = {w}, p = {pw:.4f}   (n=5: smallest attainable p is 0.0625)")
    print(f"  detectable    |diff| >= {mde:.4f} at 80% power")


# ---- S1 -------------------------------------------------------------------
g = pd.read_csv(R / "gnn_metrics.csv")
sel = "coattn_L4_cwsqrt_do0.3_adamw_lr0.0005_wd0.01_fp"
s1g = (g[(g.split == "S1") & (g.set == "test") & (g.model.str.endswith(sel))]
       .sort_values("seed")["macro_f1_occurring"].values)
s1r = pd.read_csv(R / "adjusted_rf_metrics.csv").sort_values("seed")[COL].values
assert len(s1g) == 5 and len(s1r) == 5, (len(s1g), len(s1r))
paired("S1, both drugs unseen, prior-adjusted RF vs GNN (tau_GNN = 0)", s1g, s1r)

# ---- S2 -------------------------------------------------------------------
s2g = pd.read_csv(R / "adjusted_gnn_metrics_S2.csv").sort_values("seed")[COL].values
s2r = pd.read_csv(R / "adjusted_rf_metrics_S2.csv").sort_values("seed")[COL].values
paired("S2, one drug unseen, both prior-adjusted", s2g, s2r)
