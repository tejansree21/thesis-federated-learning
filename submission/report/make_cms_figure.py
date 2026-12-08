# -*- coding: utf-8 -*-
"""Figure for the CMS case study: registered vs per-method-tuned macro RMSE (test T1), sets A and B.
Reads cms/results_budget/analysis_budget.json (which contains registered and tuned numbers, 5 seeds)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = r"D:\from desktop\thesis-federated-learning\cms"
HERE = os.path.dirname(os.path.abspath(__file__))
M = json.load(open(os.path.join(R, "results_budget", "analysis_budget.json")))["macro"]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .5,
                     "figure.dpi": 150, "savefig.dpi": 300, "axes.titlesize": 9.5, "legend.frameon": False})
def g(s, m):
    v = M["%s|T1|%s" % (s, m)]
    return v if isinstance(v, dict) else {"mean": v, "sd": 0.0}
# values quoted in the report text must match the file
chk = {("A", "fedavg"): 0.3204, ("A", "fedavg_tuned"): 0.2999, ("A", "fedper"): 0.3510, ("A", "fedper_tuned"): 0.2607,
       ("B", "fedavg"): 0.3277, ("B", "fedavg_tuned"): 0.2431, ("B", "fedper"): 0.2707, ("B", "fedper_tuned"): 0.1841,
       ("A", "scaffold"): 0.3231, ("A", "scaffold_tuned"): 0.3088, ("B", "scaffold"): 0.3189, ("B", "scaffold_tuned"): 0.2413,
       ("A", "centralised"): 0.2995, ("B", "centralised"): 0.2416, ("A", "drg_mean"): 0.3003, ("B", "drg_mean"): 0.3003}
for (s, m), v in chk.items():
    assert abs(g(s, m)["mean"] - v) < 5e-5, (s, m, g(s, m)["mean"], v)
groups = [("FedAvg", "fedavg", "fedavg_tuned"), ("FedPer", "fedper", "fedper_tuned"), ("SCAFFOLD", "scaffold", "scaffold_tuned")]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True)
for ax, s, title in zip(axs, ("A", "B"), ("Feature set A (DRG, volume, rurality)", "Feature set B (A + log submitted charge)")):
    x = np.arange(len(groups))
    reg = [g(s, a_)["mean"] for _, a_, _ in groups]; regsd = [g(s, a_)["sd"] for _, a_, _ in groups]
    tun = [g(s, b_)["mean"] for _, _, b_ in groups]; tunsd = [g(s, b_)["sd"] for _, _, b_ in groups]
    for xi, r_, t_ in zip(x, reg, tun):
        ax.annotate("", xy=(xi, t_), xytext=(xi, r_), arrowprops=dict(arrowstyle="->", color="#777777", lw=1))
    ax.errorbar(x, reg, yerr=regsd, fmt="o", mfc="white", mec="#0072B2", ecolor="#0072B2", ms=7, capsize=2, label="registered setting (lr 0.01, 30 rounds)")
    ax.errorbar(x, tun, yerr=tunsd, fmt="o", color="#0072B2", ms=7, capsize=2, label="tuned per method")
    ax.axhline(g(s, "drg_mean")["mean"], color="#D55E00", lw=1.2, ls="--", label="per-DRG lookup (no model)")
    ax.axhline(g(s, "centralised")["mean"], color="#333333", lw=1.2, ls=":", label="centralised")
    ax.set_xticks(x); ax.set_xticklabels([n for n, _, _ in groups]); ax.set_title(title); ax.set_ylim(0.17, 0.36); ax.set_xlim(-0.5, 2.5)
axs[0].set_ylabel("Macro RMSE, test T1 (log payment; lower is better)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
out = os.path.join(HERE, "fig_cms_budget.png"); fig.savefig(out, bbox_inches="tight", facecolor="white"); print("wrote", out)
