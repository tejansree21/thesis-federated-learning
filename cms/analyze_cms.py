"""Analysis of cms/results/run_*.json exactly as pre-registered in cms/PREREGISTRATION.md. Writes cms/results/analysis.md and analysis.json.

Per-state RMSE (log-payment units) from the stored [n, sse, sae, sum_y, sum_y2] in standardised units; macro RMSE = mean over states.
Paired comparisons against FedAvg: per-state difference averaged over seeds, 10,000-resample bootstrap over states for the 95% CI;
'supported' needs the CI to exclude 0 AND the same sign of the all-state mean difference in at least 4 of 5 seeds.
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
card = json.load(open(os.path.join(HERE, "..", "cms_data", "prepared", "data_card.json")))
SD = card["scalers"]["log_payment"][1]
STATES = card["states"]
MECH = ["fedavg", "fedprox", "adaptive", "agent", "fedper", "scaffold"]
ALL = ["drg_mean", "local", "centralised"] + MECH
TESTS = ["T1", "T2", "T3"]
NB = 10000

runs = {}
for f in sorted(glob.glob(os.path.join(RES, "run_*_s*.json"))):
    r = json.load(open(f))
    runs[(r["feature_set"], r["seed"])] = r
sets = sorted({k[0] for k in runs})
seeds = {fs: sorted(s for (f, s) in runs if f == fs) for fs in sets}


def per_state(fs, seed, method, test, kind="rmse"):
    """Vector over STATES (nan where the state has no rows in that test)."""
    m = runs[(fs, seed)]["methods"].get(method)
    if m is None or m.get("diverged"):
        return None
    out = np.full(len(STATES), np.nan)
    for i, st in enumerate(STATES):
        c = m[test].get(st)
        if c and c[0] > 0:
            out[i] = np.sqrt(c[1] / c[0]) * SD if kind == "rmse" else c[2] / c[0] * SD
    return out


def stack(fs, method, test, kind="rmse"):
    rows = [per_state(fs, s, method, test, kind) for s in seeds[fs]]
    return None if any(r is None for r in rows) else np.array(rows)        # (seeds, states)


def pooled(fs, seed, method, test):
    m = runs[(fs, seed)]["methods"][method][test]
    n = sum(c[0] for c in m.values()); sse = sum(c[1] for c in m.values()); sy = sum(c[3] for c in m.values()); sy2 = sum(c[4] for c in m.values())
    var = sy2 / n - (sy / n) ** 2
    return np.sqrt(sse / n) * SD, 1 - (sse / n) / var


def paired(fs, test, method, ref="fedavg", kind="rmse", rng=np.random.default_rng(0)):
    a, b = stack(fs, method, test, kind), stack(fs, ref, test, kind)
    if a is None or b is None:
        return None
    d = a - b                                              # (seeds, states)
    ok = ~np.isnan(d).any(0)
    dm = d[:, ok].mean(0)                                  # per-state, seed-averaged
    boots = np.array([dm[rng.integers(0, len(dm), len(dm))].mean() for _ in range(NB)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    mean = float(dm.mean())
    per_seed = np.nanmean(d, axis=1)
    agree = int((np.sign(per_seed) == np.sign(mean)).sum())
    return dict(mean=mean, lo=float(lo), hi=float(hi), seeds_agree=agree, n_seeds=len(per_seed), per_seed=[float(x) for x in per_seed],
                supported=bool((lo > 0 or hi < 0) and agree >= 4))


out = {"sets": sets, "seeds": seeds, "macro": {}, "vs_fedavg": {}, "pooled": {}, "worst_state": {}, "hypotheses": {}}
md = ["# CMS inpatient payments on fedplug: results (analysis follows cms/PREREGISTRATION.md)", "",
      f"Runs found: {', '.join(f'{fs} x {len(seeds[fs])} seeds' for fs in sets)}. Errors are in log-payment units (about relative error: 0.10 is roughly 10%). "
      "Lower is better. Mean +- SD over seeds of the macro RMSE (mean over states).", ""]

for fs in sets:
    for test in TESTS:
        md += [f"## Feature set {fs}, test {test}", "", "| method | macro RMSE | pooled RMSE | pooled R^2 | worst-state RMSE (>=30 rows) | diff vs FedAvg [95% CI] | supported |", "|---|---|---|---|---|---|---|"]
        for m in ALL:
            s = stack(fs, m, test)
            if s is None:
                md.append(f"| {m} | diverged or missing | | | | | |"); continue
            macro = np.nanmean(s, axis=1)
            pr = np.array([pooled(fs, sd, m, test) for sd in seeds[fs]])
            n_rows = np.array([[runs[(fs, sd)]["split"][st][{"T1": "t1", "T2": "t2", "T3": "t3"}[test]] for st in STATES] for sd in seeds[fs]])
            worst = np.array([np.nanmax(np.where(n_rows[i] >= 30, s[i], np.nan)) for i in range(len(s))])
            p = paired(fs, test, m) if m != "fedavg" else None
            cmp_txt = f"{p['mean']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}] ({p['seeds_agree']}/{p['n_seeds']} seeds agree)" if p else ""
            md.append(f"| {m} | {macro.mean():.4f} +- {macro.std(ddof=1) if len(macro) > 1 else 0:.4f} | {pr[:, 0].mean():.4f} | {pr[:, 1].mean():.3f} | "
                      f"{worst.mean():.3f} (range {worst.min():.3f} to {worst.max():.3f}) | {cmp_txt} | {'yes' if p and p['supported'] else ('no' if p else '')} |")
            out["macro"][f"{fs}|{test}|{m}"] = dict(mean=float(macro.mean()), sd=float(macro.std(ddof=1)) if len(macro) > 1 else 0.0, per_seed=[float(x) for x in macro])
            out["pooled"][f"{fs}|{test}|{m}"] = dict(rmse=float(pr[:, 0].mean()), r2=float(pr[:, 1].mean()))
            out["worst_state"][f"{fs}|{test}|{m}"] = dict(mean=float(worst.mean()), min=float(worst.min()), max=float(worst.max()))
            if p:
                out["vs_fedavg"][f"{fs}|{test}|{m}"] = p
        md.append("")

H = out["hypotheses"]
md += ["## Pre-registered hypotheses", ""]
g = lambda fs, test, m: out["vs_fedavg"].get(f"{fs}|{test}|{m}")      # noqa: E731
if "A" in sets:
    p = g("A", "T2", "fedper")
    H["H1"] = dict(supported=bool(p and p["supported"] and p["mean"] < 0), detail=p)
    md.append(f"- **H1 (confirmatory, set A, T2: FedPer < FedAvg):** {'SUPPORTED' if H['H1']['supported'] else 'NOT SUPPORTED'}"
              + (f" (difference {p['mean']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}], {p['seeds_agree']}/{p['n_seeds']} seeds agree)." if p else " (no data)."))
    if "A_state" in sets:
        q = g("A_state", "T2", "fedper")
        if p and q:
            shrinks = abs(q["mean"]) < 0.5 * abs(p["mean"])
            incl0 = q["lo"] <= 0 <= q["hi"]
            H["H1b"] = dict(supported=bool(shrinks or incl0), gap_A=p["mean"], gap_A_state=q["mean"], ci_A_state=[q["lo"], q["hi"]])
            md.append(f"- **H1b (gap shrinks by more than half, or CI includes 0, when the global model is told the state):** "
                      f"{'SUPPORTED' if H['H1b']['supported'] else 'NOT SUPPORTED'} (gap {p['mean']:+.4f} on A, {q['mean']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] on A_state)"
                      + ("" if H["H1"]["supported"] else "; note H1 itself was not supported, so this is interpretive only") + ".")
    p1, p2 = g("A", "T1", "local"), g("A", "T2", "local")
    H["H3"] = dict(supported=bool(p1 and p2 and p1["supported"] and p2["supported"] and p1["mean"] > 0 and p2["mean"] > 0))
    md.append(f"- **H3 (local-only worse than FedAvg, set A, T1 and T2):** {'SUPPORTED' if H['H3']['supported'] else 'NOT SUPPORTED'}"
              + (f" (T1 {p1['mean']:+.4f}, T2 {p2['mean']:+.4f})." if p1 and p2 else "."))
if "A" in sets and "B" in sets:
    from scipy.stats import spearmanr
    ra = [out["macro"][f"A|T2|{m}"]["mean"] for m in MECH]
    rb = [out["macro"][f"B|T2|{m}"]["mean"] for m in MECH]
    rho = float(spearmanr(ra, rb)[0])
    H["H2"] = dict(supported=bool(rho >= 0.6), spearman=rho, set_A=dict(zip(MECH, ra)), set_B=dict(zip(MECH, rb)))
    md.append(f"- **H2 (mechanism ranking stable across A and B, Spearman >= 0.6):** {'SUPPORTED' if rho >= 0.6 else 'NOT SUPPORTED'} (rho = {rho:.2f}; six near-tied methods, so this is a weak test).")
fails = []
for fs in [s for s in ("A", "B") if s in sets]:
    for m in ["local", "centralised"] + MECH:
        p = paired(fs, "T1", m, ref="drg_mean")
        if p is None or not (p["mean"] < 0 and p["supported"]):
            fails.append(f"{fs}/{m}" + ("" if p is None else f" ({p['mean']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}])"))
H["H5"] = dict(failing=fails)
md.append("- **H5 (every learned method beats the DRG-mean lookup on T1 macro RMSE, sets A and B):** "
          + ("SUPPORTED for all." if not fails else "NOT SUPPORTED for: " + "; ".join(fails) + ". Where a method does not beat a lookup table, the write-up must say so."))
if "A" in sets:
    d6 = {m: out["macro"][f"A|T3|{m}"]["mean"] - out["macro"][f"A|T1|{m}"]["mean"] for m in ALL}
    H["H6"] = d6
    md.append("- **H6 (descriptive, set A, T3 minus T1 macro RMSE, i.e. 2024 vs held-out 2023 rows):** " + ", ".join(f"{m} {v:+.4f}" for m, v in d6.items()) + ".")
md += ["", "- **H4 (descriptive):** worst-state RMSE is in the tables above (mean and range over seeds); no inferential claim.", ""]
md += ["Exploratory: every comparison other than H1 carries no multiplicity adjustment and is labelled exploratory. Diverged runs would show as 'diverged or missing'."]
json.dump(out, open(os.path.join(RES, "analysis.json"), "w"), indent=1, default=float)
open(os.path.join(RES, "analysis.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
