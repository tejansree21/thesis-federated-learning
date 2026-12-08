"""EXPLORATORY analysis of cms/results_budget (design: cms/EXPLORATORY_BUDGET.md). Writes cms/results_budget/analysis_budget.md / .json.
Same metric and paired-bootstrap rule as analyze_cms.py (10,000 resamples over states; 'supported' = CI excludes 0 and >= 4/5 seeds agree),
but every number here is exploratory. Registered results (cms/results) are shown next to the tuned ones, never replaced."""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REG, BUD = os.path.join(HERE, "results"), os.path.join(HERE, "results_budget")
card = json.load(open(os.path.join(HERE, "..", "cms_data", "prepared", "data_card.json")))
SD, STATES = card["scalers"]["log_payment"][1], card["states"]
SEEDS, SETS, NB = [0, 1, 2, 3, 4], ["A", "B"], 10000
KEY = {"t1": "T1", "t2": "T2", "t3": "T3"}


def vec(cells):
    out = np.full(len(STATES), np.nan)
    for i, st in enumerate(STATES):
        c = cells.get(st)
        if c and c[0] > 0:
            out[i] = np.sqrt(c[1] / c[0]) * SD
    return out


def collect():
    """{(fs, method): {test: array(seeds, states)}} with method names: registered ones plus '<m>_tuned'."""
    data = {}
    for fs in SETS:
        for s in SEEDS:
            reg = json.load(open(os.path.join(REG, f"run_{fs}_s{s}.json")))["methods"]
            for m in ["drg_mean", "local", "centralised", "fedavg", "fedper", "scaffold"]:
                for t in KEY.values():
                    data.setdefault((fs, m), {}).setdefault(t, {})[s] = vec(reg[m][t])
            for m, name in [("central_tuned", "centralised_tuned"), ("fedavg", "fedavg_tuned"), ("fedper", "fedper_tuned"), ("scaffold", "scaffold_tuned")]:
                p = os.path.join(BUD, f"final_{fs}_s{s}_{m}.json")
                if not os.path.exists(p):
                    continue
                r = json.load(open(p))["result"]
                if r.get("diverged"):
                    continue
                for t in KEY.values():
                    data.setdefault((fs, name), {}).setdefault(t, {})[s] = vec(r[t])
    return {k: {t: np.array([v[s] for s in SEEDS if s in v]) for t, v in tv.items()} for k, tv in data.items()}


def paired(a, b, rng):
    if a.shape != b.shape:
        return None
    d = a - b
    ok = ~np.isnan(d).any(0)
    dm = d[:, ok].mean(0)
    boots = np.array([dm[rng.integers(0, len(dm), len(dm))].mean() for _ in range(NB)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    mean = float(dm.mean())
    agree = int((np.sign(np.nanmean(d, axis=1)) == np.sign(mean)).sum())
    return dict(mean=mean, lo=float(lo), hi=float(hi), agree=agree, n=int(a.shape[0]), supported=bool((lo > 0 or hi < 0) and agree >= 4))


D = collect()
rng = np.random.default_rng(0)
chosen = json.load(open(os.path.join(BUD, "chosen.json")))
ORDER = ["drg_mean", "local", "centralised", "centralised_tuned", "fedavg", "fedavg_tuned", "fedper", "fedper_tuned", "scaffold", "scaffold_tuned"]
md = ["# CMS study, EXPLORATORY budget check: results", "",
      "Exploratory: not pre-registered (see `EXPLORATORY_BUDGET.md`). Registered numbers (no suffix) are from `results/`; `_tuned` use a per-method lr and rounds chosen on the local validation rows of tuning split 100. "
      "Macro RMSE in log-payment units, mean +- SD over seeds 0 to 4.", "", "## Chosen settings (lowest local-validation macro RMSE)", "",
      "| set | method | lr | rounds | validation macro RMSE |", "|---|---|---|---|---|"]
for k, v in chosen.items():
    fs, m = k.split("|")
    md.append(f"| {fs} | {m} | {v['lr']} | {v['rounds'] if v['rounds'] else '60 epochs'} | {v['val_macro_rmse']:.4f} |")
out = {"chosen": chosen, "macro": {}, "paired": {}}
for fs in SETS:
    for t in ["T1", "T2", "T3"]:
        md += ["", f"## Feature set {fs}, test {t}", "", "| method | macro RMSE |", "|---|---|"]
        for m in ORDER:
            if (fs, m) in D and t in D[(fs, m)] and len(D[(fs, m)][t]):
                mac = np.nanmean(D[(fs, m)][t], axis=1)
                md.append(f"| {m} | {mac.mean():.4f} +- {mac.std(ddof=1):.4f} (n={len(mac)}) |")
                out["macro"][f"{fs}|{t}|{m}"] = float(mac.mean())
COMP = [("Q1 tuned FedAvg vs DRG-mean lookup", "fedavg_tuned", "drg_mean", ["T1"]),
        ("Q2 tuned FedAvg vs tuned centralised", "fedavg_tuned", "centralised_tuned", ["T1", "T2"]),
        ("Q3 tuned FedPer vs tuned FedAvg", "fedper_tuned", "fedavg_tuned", ["T1", "T2", "T3"]),
        ("Q3b registered FedPer vs registered FedAvg (for reference)", "fedper", "fedavg", ["T1", "T2"]),
        ("Q4 local-only (registered) vs tuned FedAvg", "local", "fedavg_tuned", ["T1", "T2"]),
        ("Q5 tuned SCAFFOLD vs tuned FedAvg", "scaffold_tuned", "fedavg_tuned", ["T1", "T2"]),
        ("Effect of tuning: tuned FedAvg minus registered FedAvg", "fedavg_tuned", "fedavg", ["T1", "T2"]),
        ("Tuned centralised vs DRG-mean lookup", "centralised_tuned", "drg_mean", ["T1"])]
md += ["", "## Paired comparisons (difference = first minus second; negative favours the first; 95% bootstrap CI over states)", ""]
for title, a, b, tests in COMP:
    md += [f"### {title}", "", "| set | test | difference [95% CI] | seeds agree | CI excludes 0 and >=4 seeds agree |", "|---|---|---|---|---|"]
    for fs in SETS:
        for t in tests:
            if (fs, a) in D and (fs, b) in D and t in D[(fs, a)] and t in D[(fs, b)]:
                p = paired(D[(fs, a)][t], D[(fs, b)][t], rng)
                if p:
                    out["paired"][f"{title}|{fs}|{t}"] = p
                    md.append(f"| {fs} | {t} | {p['mean']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}] | {p['agree']}/{p['n']} | {'yes' if p['supported'] else 'no'} |")
    md.append("")
open(os.path.join(BUD, "analysis_budget.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
json.dump(out, open(os.path.join(BUD, "analysis_budget.json"), "w"), indent=1)
print("\n".join(md))
