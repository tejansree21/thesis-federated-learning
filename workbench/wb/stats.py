"""Paired comparison of two methods on the same fixed test rows.

Rule (same as the thesis CMS study): 'supported' = the 95% bootstrap CI of the paired difference excludes 0 AND at least 80% of the seeds
agree in sign. With 8 or more sites the bootstrap resamples SITES (the clients are the unit of generalisation) on the macro metric; with
fewer sites it resamples test ROWS on the pooled metric, because a bootstrap over a handful of sites means nothing. Differences are
(first minus second), and every metric is lower-is-better, so a negative difference favours the first method.
"""
import numpy as np

MIN_SITES_FOR_SITE_BOOTSTRAP = 8
NB_SITES, NB_ROWS = 4000, 600


def compare(a, b, task, which="test", seed=0):
    """a, b: {seed: dict(results={which: summary}, rows={which: loss array})} for methods A and B. Returns None if not comparable."""
    seeds = sorted(set(a) & set(b))
    seeds = [s for s in seeds if which in a[s]["results"] and which in b[s]["results"]]
    if not seeds:
        return None
    rng = np.random.default_rng(seed)
    sites = sorted(set.intersection(*[set(s for s, v in a[k]["results"][which]["per_site"].items() if v["n"] >= 10) &
                                      set(s for s, v in b[k]["results"][which]["per_site"].items() if v["n"] >= 10) for k in seeds]))
    per_seed_macro = [float(np.mean([a[k]["results"][which]["per_site"][s]["primary"] - b[k]["results"][which]["per_site"][s]["primary"] for s in sites])) if sites else float("nan")
                      for k in seeds]
    per_seed_pooled = [a[k]["results"][which]["pooled"] - b[k]["results"][which]["pooled"] for k in seeds]
    if len(sites) >= MIN_SITES_FOR_SITE_BOOTSTRAP:
        mode, per_seed = "sites", per_seed_macro
        d = np.array([[a[k]["results"][which]["per_site"][s]["primary"] - b[k]["results"][which]["per_site"][s]["primary"] for s in sites] for k in seeds])
        dm = d.mean(0)
        boots = np.array([dm[rng.integers(0, len(dm), len(dm))].mean() for _ in range(NB_SITES)])
        mean = float(dm.mean())
    else:
        mode, per_seed = "rows", per_seed_pooled
        la = np.mean([a[k]["rows"][which] for k in seeds], axis=0)
        lb = np.mean([b[k]["rows"][which] for k in seeds], axis=0)
        n = len(la)
        if n == 0 or len(lb) != n:
            return None
        link = (lambda m: m) if task == "classification" else np.sqrt
        tstd = a[seeds[0]]["results"][which].get("target_std", 1.0)
        mean = float(link(la.mean()) - link(lb.mean())) * (1.0 if task == "classification" else tstd)
        boots = []
        for _ in range(NB_ROWS // 50):
            idx = rng.integers(0, n, (50, n))
            boots.append(link(la[idx].mean(1)) - link(lb[idx].mean(1)))
        boots = np.concatenate(boots) * (1.0 if task == "classification" else tstd)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    agree = int(sum(np.sign(x) == np.sign(mean) for x in per_seed if np.isfinite(x)))
    return dict(mode=mode, which=which, mean=mean, lo=float(lo), hi=float(hi), agree=agree, n_seeds=len(seeds), n_sites=len(sites),
                per_seed=[float(x) for x in per_seed], supported=bool((lo > 0 or hi < 0) and agree >= 0.8 * len(seeds)))
