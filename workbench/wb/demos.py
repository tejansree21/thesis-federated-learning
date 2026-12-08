"""Demo datasets for trying the workbench without your own files. All are generated or built from public data; nothing is downloaded here."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CMS_RAW = os.path.join(HERE, "..", "..", "cms_data", "raw", "inpatient_2023.csv")


def synthetic_classification(n_sites=6, seed=0):
    """Label-skewed sites with one site-specific shift. Several sites never see every class."""
    rng = np.random.default_rng(seed)
    files = {}
    for s in range(n_sites):
        n = int(rng.integers(300, 900))
        x1, x2, x3 = rng.normal(0.4 * s, 1, n), rng.normal(0, 1, n), rng.normal(0, 1, n)
        group = rng.choice(["north", "south", "east"], n)
        score = x1 + 0.8 * x2 - 0.5 * x3 + (group == "north") * 0.9 + 0.4 * rng.normal(size=n)
        cut = np.quantile(score, [0.33 + 0.05 * (s % 3), 0.7 + 0.04 * (s % 2)])
        label = np.digitize(score, cut)
        if s % 3 == 2:
            label = np.where(label == 2, 1, label)                 # this site never sees class 2
        files[f"site_{s + 1}.csv"] = pd.DataFrame(dict(x1=x1, x2=x2, x3=x3, region=group, label=np.array(["low", "mid", "high"])[label]))
    return files, dict(target="label", task="classification")


def synthetic_regression(n_sites=8, seed=1):
    """A shared signal plus a site-specific intercept and a site-specific slope on one feature."""
    rng = np.random.default_rng(seed)
    files = {}
    for s in range(n_sites):
        n = int(rng.integers(200, 700))
        x1, x2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
        kind = rng.choice(["a", "b", "c", "d"], n)
        y = 2 * x1 - x2 + (kind == "a") * 1.5 + 0.6 * (s - n_sites / 2) + (0.3 * s) * x2 + 0.4 * rng.normal(size=n)
        files[f"site_{s + 1}.csv"] = pd.DataFrame(dict(x1=x1, x2=x2, kind=kind, outcome=y))
    return files, dict(target="outcome", task="regression")


def cms_example(frac=0.2, seed=0):
    """Real public data: CMS Medicare inpatient payments by hospital and DRG, DY2023, sites = US states, a fifth of the rows. Needs cms/download_cms.py to have run."""
    if not os.path.exists(CMS_RAW):
        return None
    d = pd.read_csv(CMS_RAW, dtype=str, encoding="latin-1")
    for c in ["Tot_Dschrgs", "Avg_Submtd_Cvrd_Chrg", "Avg_Tot_Pymt_Amt"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["Tot_Dschrgs", "Avg_Submtd_Cvrd_Chrg", "Avg_Tot_Pymt_Amt"])
    d = d[(d.Tot_Dschrgs > 0) & (d.Avg_Submtd_Cvrd_Chrg > 0) & (d.Avg_Tot_Pymt_Amt > 0)]
    t = pd.DataFrame(dict(state=d.Rndrng_Prvdr_State_Abrvtn, hospital=d.Rndrng_Prvdr_CCN, drg=d.DRG_Cd,
                          log_discharges=np.log(d.Tot_Dschrgs), rural_urban_code=d.Rndrng_Prvdr_RUCA, log_charge=np.log(d.Avg_Submtd_Cvrd_Chrg),
                          log_payment=np.log(d.Avg_Tot_Pymt_Amt)))
    t = t.sample(frac=frac, random_state=seed).reset_index(drop=True)
    return {"cms_inpatient_2023.csv": t}, dict(target="log_payment", task="regression", site_col="state", group_col="hospital", cat_cols=["drg", "rural_urban_code"])


DEMOS = {
    "synthetic-classification": dict(title="Synthetic classification (6 sites, label skew)", build=synthetic_classification),
    "synthetic-regression": dict(title="Synthetic regression (8 sites, site-specific effects)", build=synthetic_regression),
    "cms": dict(title="CMS Medicare inpatient payments (real public data, 51 states, 20% sample)", build=cms_example),
}
