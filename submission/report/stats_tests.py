# -*- coding: utf-8 -*-
"""Significance tests added for the NCI report (rubric asks for statistical tools / levels of significance).
Reads the same result files as the thesis; writes stats_results.json.  n = 3 seeds per mechanism, so tests have little power:
a non-significant result here means 'cannot be separated', not 'equal'."""
import json, itertools, os
import numpy as np
from scipy import stats
R = r"D:\from desktop\thesis-federated-learning"
H = R + r"\fl\history"
files = {
 "FedAvg":   ["fedavg_history.json", "fedavg_seed2_history.json", "fedavg_seed3_history.json"],
 "FedProx":  ["fedprox_history.json", "fedprox_seed2_history.json", "fedprox_seed3_history.json"],
 "FedPer":   ["fedper_history.json", "fedper_seed2_history.json", "fedper_seed3_history.json"],
 "Adaptive": ["phase3_adaptive_history.json", "phase3_adaptive_seed2_history.json", "phase3_adaptive_seed3_history.json"],
 "Confound": ["phase3_confound_history.json", "phase3_confound_seed2_history.json", "phase3_confound_seed3_history.json"],
}
acc = {}
for k, fl in files.items():
    v = []
    for f in fl:
        h = json.load(open(os.path.join(H, f)))
        last = [e for e in h if "eval" in e][-1]
        assert last["round"] == 15, (f, last["round"])
        v.append(100 * last["eval"]["accuracy"])
    acc[k] = v
out = {"final_accuracy_per_seed": acc}
out["mean_sd"] = {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in acc.items()}
tied = ["FedAvg", "FedProx", "FedPer", "Adaptive"]
F, p = stats.f_oneway(*[acc[k] for k in tied])
out["anova_tied4"] = {"F": float(F), "p": float(p)}
# confound-aware against each of the four, Welch t, Holm-corrected
raw = []
for k in tied:
    t, pv = stats.ttest_ind(acc["Confound"], acc[k], equal_var=False); raw.append((k, float(t), float(pv)))
order = sorted(range(4), key=lambda i: raw[i][2]); holm = [None] * 4; prev = 0
for rank, i in enumerate(order):
    adj = min(1.0, raw[i][2] * (4 - rank)); prev = max(prev, adj); holm[i] = prev
out["confound_vs"] = {raw[i][0]: {"t": raw[i][1], "p_raw": raw[i][2], "p_holm": holm[i]} for i in range(4)}
pooled = np.concatenate([acc[k] for k in tied])
t, pv = stats.ttest_ind(acc["Confound"], pooled, equal_var=False)
out["confound_vs_pooled4"] = {"t": float(t), "p": float(pv), "diff_points": float(np.mean(pooled) - np.mean(acc["Confound"]))}
mw = stats.mannwhitneyu(acc["Confound"], pooled, alternative="two-sided", method="exact")
out["mannwhitney_exact_confound_vs_pooled4"] = {"U": float(mw.statistic), "p": float(mw.pvalue), "p_theory_2_over_455": 2/455}
# largest pairwise gap among tied four, Welch
pairs = {}
for a, b in itertools.combinations(tied, 2):
    t, pv = stats.ttest_ind(acc[a], acc[b], equal_var=False); pairs["%s-%s" % (a, b)] = float(pv)
out["tied_pairwise_welch_p"] = pairs; out["tied_min_p"] = min(pairs.values())

# RQ1 per-seed AUC (thesis Table B3)
auc = {"FedAvg": [0.9987, 0.9981, 0.9971], "FedPer": [0.9978, 0.9981, 0.9965], "FedProx": [0.9997, 0.9907, 0.9972],
       "Confound": [0.9918, 0.9982, 0.9930], "Adaptive": [0.9947, 0.9961, 0.9918]}
F, p = stats.f_oneway(*auc.values()); out["auc_anova5"] = {"F": float(F), "p": float(p)}
# one-sample t of delta vs centralized (0.999983) is not meaningful (comparator is a single, selected model); report only ANOVA.

# RQ2 paired per-patient IoU
pp = json.load(open(R + r"\fl\rq2_results.json"))["per_patient"]
c = np.array([x["centralized_v5"]["iou"] for x in pp]); f = np.array([x["federated_fedprox"]["iou"] for x in pp])
d = f - c
w = stats.wilcoxon(f, c, zero_method="wilcox", alternative="two-sided", method="auto")
rng = np.random.default_rng(0); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
out["rq2"] = {"n": int(len(d)), "mean_diff": float(d.mean()), "ci95_bootstrap": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
              "wilcoxon_stat": float(w.statistic), "wilcoxon_p": float(w.pvalue), "n_nonzero_pairs": int((d != 0).sum()),
              "fed_gt": int((d > 0).sum()), "fed_lt": int((d < 0).sum()), "ties": int((d == 0).sum()),
              "sign_test_p": float(stats.binomtest(int((d > 0).sum()), int((d != 0).sum()), 0.5).pvalue)}
json.dump(out, open(os.path.join(os.path.dirname(__file__), "stats_results.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
