"""Generates paper/fig/collapse.pdf -- the headline figure.

All numbers are the prior-adjusted test macro_f1_occurring from
results/protocol_collapse.md and jannat_add/.../task2_summary.csv, which is the
version of each model reported in Table II of the paper.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent / "fig" / "collapse.pdf"

prot = ["Transductive\n(both seen)", "S2\n(one unseen)", "S1\n(both unseen)"]
x = np.arange(3)

gnn = np.array([0.9505, 0.5902, 0.3138])
gnn_sd = np.array([0.0, 0.0165, 0.0425])
rf = np.array([0.8160, 0.5964, 0.3150])
rf_sd = np.array([0.0, 0.0095, 0.0272])

gnn_keep = 100 * gnn / gnn[0]
rf_keep = 100 * rf / rf[0]

plt.rcParams.update({
    "font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})

fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.3))

w = 0.34
a.bar(x - w / 2, gnn, w, yerr=gnn_sd, capsize=2.5, label="GNN",
      color="#3b6ea5", edgecolor="black", linewidth=0.5,
      error_kw=dict(lw=0.7, capthick=0.7))
a.bar(x + w / 2, rf, w, yerr=rf_sd, capsize=2.5, label="Morgan + RF",
      color="#d9d9d9", edgecolor="black", linewidth=0.5,
      error_kw=dict(lw=0.7, capthick=0.7))
for xi, v in zip(x - w / 2, gnn):
    a.text(xi, v + 0.035, f"{v:.3f}", ha="center", fontsize=6.5)
for xi, v in zip(x + w / 2, rf):
    a.text(xi, v + 0.035, f"{v:.3f}", ha="center", fontsize=6.5)
a.set_xticks(x); a.set_xticklabels(prot)
a.set_ylabel("Test Macro-F1 (occurring)")
a.set_ylim(0, 1.12)
a.legend(frameon=False, loc="upper right", fontsize=7.5)
a.set_title("(a) Absolute performance", fontsize=8.5)
a.spines[["top", "right"]].set_visible(False)

b.plot(x, gnn_keep, "o-", color="#3b6ea5", lw=1.2, ms=4, label="GNN")
b.plot(x, rf_keep, "s--", color="#444444", lw=1.2, ms=4, label="Morgan + RF")
# RF sits above GNN at every cold-start point, so label RF above its line and
# GNN below its own. Both are 100% at transductive, so that point is labelled once.
b.annotate("100%", (x[0], 100), textcoords="offset points",
           xytext=(4, 4), ha="left", fontsize=6.5, color="#444444")
for xi, v in zip(x[1:], rf_keep[1:]):
    b.annotate(f"{v:.1f}%", (xi, v), textcoords="offset points",
               xytext=(0, 8), ha="center", fontsize=7, color="#444444")
for xi, v in zip(x[1:], gnn_keep[1:]):
    b.annotate(f"{v:.1f}%", (xi, v), textcoords="offset points",
               xytext=(0, -13), ha="center", fontsize=7, color="#3b6ea5")
b.set_xticks(x); b.set_xticklabels(prot)
b.set_ylabel("Share of own transductive score (%)")
b.set_ylim(20, 112)
b.legend(frameon=False, loc="lower left", fontsize=7.5)
b.set_title("(b) Retention relative to each model's own ceiling", fontsize=8.5)
b.spines[["top", "right"]].set_visible(False)

fig.tight_layout(pad=0.4)
fig.savefig(OUT, bbox_inches="tight")
print("wrote", OUT)
