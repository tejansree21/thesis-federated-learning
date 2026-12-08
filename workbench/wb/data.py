"""Data layer of the fedplug workbench: load site tables, check the federation contract, preprocess, split, profile.

Everything here treats uploads as untrusted: CSV text only (pandas, no pickle), hard caps on files, rows, columns and sites.
Shared preprocessing (numeric scaler, category vocabularies, target scaler) is fitted on the POOLED TRAINING rows only, never on validation or
test rows. In a real deployment that step must come from a public reference or a federated statistics protocol; the workbench pools the
training rows because it is a simulation on one machine, and the report says so.
"""
import io
import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fedplug.core import stable_seed

MAX_SITES = 200
MAX_ROWS = 1_000_000
MAX_COLS = 500
MAX_LEVELS = 200
MIN_LEVEL_COUNT = 5
MIN_TEST_ROWS_MACRO = 10
OTHER, MISSING = "__other__", "__missing__"


@dataclass
class Spec:
    target: str
    task: str = "auto"                    # auto | classification | regression
    site_col: str = ""                    # when a single table holds every site
    group_col: str = ""                   # optional: whole groups (e.g. hospitals) held out inside each site
    cat_cols: list = field(default_factory=list)       # force these to categorical
    drop_cols: list = field(default_factory=list)      # ids and other columns to ignore
    nuis_cols: list = field(default_factory=list)      # nuisance columns for the confound probe (classification only)
    split_seed: int = 0
    test_frac: float = 0.20
    val_frac: float = 0.10
    group_holdout_frac: float = 0.20

    @staticmethod
    def from_dict(d):
        keys = Spec.__dataclass_fields__.keys()
        return Spec(**{k: v for k, v in d.items() if k in keys})


def clean_name(name, used):
    base = re.sub(r"[^A-Za-z0-9_.\- ]", "_", str(name))[:60] or "site"
    n, out = 1, base
    while out in used:
        n += 1
        out = f"{base}_{n}"
    return out


def read_csv_bytes(raw: bytes, name="table"):
    df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    if df.shape[1] > MAX_COLS:
        raise ValueError(f"{name}: {df.shape[1]} columns exceeds the cap of {MAX_COLS}")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_tables(files, site_col=""):
    """files: [(name, bytes)]. One file + site_col splits by that column; otherwise each file is one site."""
    if not files:
        raise ValueError("no data files")
    tables, used = {}, set()
    if site_col:
        if len(files) != 1:
            raise ValueError("a site column needs exactly one table")
        df = read_csv_bytes(files[0][1], files[0][0])
        if site_col not in df.columns:
            raise ValueError(f"site column {site_col!r} not found; columns are {list(df.columns)[:20]}")
        for key, part in df.groupby(site_col, sort=True):
            name = clean_name(key, used)
            used.add(name)
            tables[name] = part.drop(columns=[site_col]).reset_index(drop=True)
    else:
        for name, raw in files:
            site = clean_name(re.sub(r"\.csv$", "", name, flags=re.I), used)
            used.add(site)
            tables[site] = read_csv_bytes(raw, name)
    if len(tables) > MAX_SITES:
        raise ValueError(f"{len(tables)} sites exceeds the cap of {MAX_SITES}")
    if sum(len(t) for t in tables.values()) > MAX_ROWS:
        raise ValueError(f"more than {MAX_ROWS} rows in total")
    return tables


def infer_task(tables, target):
    s = pd.concat([t[target] for t in tables.values() if target in t.columns], ignore_index=True).dropna()
    if not pd.api.types.is_numeric_dtype(s):
        return "classification"
    return "classification" if s.nunique() <= 15 and np.allclose(s, np.round(s)) else "regression"


def column_roles(tables, spec):
    """Which columns are features, and of which kind. Returns (numeric, categorical, excluded{col: reason})."""
    first = next(iter(tables.values()))
    pooled = pd.concat(tables.values(), ignore_index=True)
    skip = {spec.target, spec.group_col} | set(spec.drop_cols) | set(spec.nuis_cols)
    numeric, categorical, excluded = [], [], {}
    for c in first.columns:
        if c in skip:
            continue
        s = pooled[c]
        if s.notna().sum() == 0:
            excluded[c] = "all values missing"
        elif s.nunique(dropna=True) <= 1:
            excluded[c] = "constant"
        elif c in spec.cat_cols or not pd.api.types.is_numeric_dtype(s):
            if s.nunique() > MAX_LEVELS and s.nunique() > 0.5 * len(s) and c not in spec.cat_cols:
                excluded[c] = f"looks like an identifier ({s.nunique()} distinct values in {len(s)} rows); name it in 'treat as categorical' to keep it (top {MAX_LEVELS} levels)"
            else:
                categorical.append(c)
        else:
            numeric.append(c)
    return numeric, categorical, excluded


def contract_checks(tables, spec):
    """Human-readable checks of what federated averaging requires. Each: dict(id, status ok|warn|fail, title, detail)."""
    out = []
    add = lambda i, st, t, d: out.append(dict(id=i, status=st, title=t, detail=d))  # noqa: E731
    sites = list(tables)
    n_tot = sum(len(t) for t in tables.values())
    add("sites", "ok" if len(sites) >= 2 else "fail", f"{len(sites)} site(s), {n_tot:,} rows",
        "Federation needs at least two sites." if len(sites) < 2 else
        f"Rows per site: min {min(len(t) for t in tables.values()):,}, median {int(np.median([len(t) for t in tables.values()])):,}, max {max(len(t) for t in tables.values()):,}.")
    cols = [set(t.columns) for t in tables.values()]
    common = set.intersection(*cols)
    diff = {s: sorted(set.union(*cols) - set(t.columns)) for s, t in tables.items() if set(t.columns) != set.union(*cols)}
    add("schema", "ok" if not diff else "fail", "Same columns at every site" if not diff else "Sites disagree on columns",
        "Every site has the same columns, so one shared feature layout is possible." if not diff else
        "Averaging weights needs the same features in the same order at every site. Missing columns per site: " + "; ".join(f"{s}: {c[:6]}" for s, c in list(diff.items())[:6]))
    if diff:
        return out                      # the remaining checks need one shared column layout
    if spec.target not in common:
        add("target", "fail", f"Target column {spec.target!r} not present at every site", "Pick a target column that exists in every site's table.")
        return out
    task = infer_task(tables, spec.target) if spec.task == "auto" else spec.task
    if task == "regression":
        bad = [s for s, t in tables.items() if not pd.api.types.is_numeric_dtype(t[spec.target])]
        add("target", "fail" if bad else "ok", "Numeric target" if not bad else "Target is not numeric", f"Regression target {spec.target!r}." if not bad else f"Non-numeric at: {bad[:5]}")
    else:
        classes = sorted({str(v) for t in tables.values() for v in t[spec.target].dropna().unique()})
        missing = {s: len(classes) - t[spec.target].nunique() for s, t in tables.items() if t[spec.target].nunique() < len(classes)}
        add("target", "ok" if len(classes) >= 2 else "fail", f"{len(classes)} classes: {', '.join(classes[:8])}{'…' if len(classes) > 8 else ''}",
            ("All sites share one label vocabulary (the union above)." if not missing else
             f"{len(missing)} site(s) do not see every class (label skew); this is the heterogeneity the mechanisms are meant to handle.")
            if len(classes) >= 2 else "A classification target needs at least two classes.")
        if spec.nuis_cols and task == "classification":
            add("nuis", "ok", f"Nuisance columns for the confound probe: {', '.join(spec.nuis_cols)}", "They are removed from the features and given only to the probe.")
    num, cat, excl = column_roles(tables, spec)
    add("features", "ok" if (num or cat) else "fail", f"{len(num)} numeric and {len(cat)} categorical feature columns",
        ("Excluded: " + "; ".join(f"{c} ({r})" for c, r in list(excl.items())[:6])) if excl else "No columns were excluded automatically.")
    codeish = []
    for c in num:
        s = pd.concat([t[c] for t in tables.values()], ignore_index=True).dropna()
        if len(s) and np.allclose(s, np.round(s)) and 12 < s.nunique() <= 1500 and (s.nunique() < 0.05 * len(s) or re.search(r"(^|_)(code|cd|id|drg|icd|zip|fips|ccn|npi)($|_)", c, re.I)):
            codeish.append(f"{c} ({s.nunique()} distinct whole numbers)")
    if codeish:
        add("codes", "warn", "Numeric columns that look like codes", "Treated as ordinary numbers, which is wrong for codes such as diagnosis groups, zip codes or ids (003 is not 'smaller' than 470). If any are codes, tick them under 'Treat as categorical' in Column roles. Candidates: " + "; ".join(codeish[:6]) + ".")
    miss = {c: float(pd.concat([t[c] for t in tables.values()]).isna().mean()) for c in num + cat}
    heavy = {c: m for c, m in miss.items() if m > 0.2}
    add("missing", "warn" if heavy else "ok", "Missing values" if not heavy else "Columns with more than 20% missing",
        "Numeric gaps are filled with the pooled training median (plus an indicator column when more than 1% is missing); categorical gaps become their own level."
        + ("" if not heavy else " Heavy: " + ", ".join(f"{c} {m:.0%}" for c, m in list(heavy.items())[:5])))
    tiny = [s for s, t in tables.items() if len(t) < 50]
    if tiny:
        add("tiny", "warn", f"{len(tiny)} site(s) have fewer than 50 rows", "Their local-only models will be weak and their per-site metrics noisy; sites with fewer than 10 test rows are left out of the macro averages.")
    add("boundary", "ok", "Only model tensors cross the site boundary",
        "A site returns weights, a sample count and a few scalars (checked by fedplug's tests), never rows. The workbench runs all sites in one local process; it simulates the protocol, it is not a privacy guarantee.")
    add("preproc", "ok", "Shared preprocessing is fitted on pooled training rows only",
        "Scalers, category vocabularies and the target scaler come from the pooled training rows (never validation or test rows). In a real deployment these must come from a public reference or a federated statistics step.")
    return out


# ---------------------------------------------------------------- preprocessing and splits
def split_indices(df, spec, site):
    """Row indices per partition for one site. With a group column, a fraction of whole groups becomes 'unseen' test data."""
    rng = np.random.default_rng(stable_seed("split", site, spec.split_seed))
    n = len(df)
    idx = np.arange(n)
    unseen = np.array([], int)
    if spec.group_col and spec.group_col in df.columns:
        groups = df[spec.group_col].astype(str).to_numpy()
        ug = np.unique(groups)
        if len(ug) >= 3:
            ug = ug[rng.permutation(len(ug))]
            k = max(1, int(round(spec.group_holdout_frac * len(ug))))
            mask = np.isin(groups, ug[:k])
            unseen, idx = idx[mask], idx[~mask]
    idx = idx[rng.permutation(len(idx))]
    nt = int(round(spec.test_frac * len(idx)))
    test, rest = idx[:nt], idx[nt:]
    nv = int(round(spec.val_frac * len(rest)))
    return dict(train=rest[nv:], val=rest[:nv], test=test, unseen=unseen)


@dataclass
class Prepared:
    task: str
    classes: list
    feature_names: list
    cat_names: list
    sites: list
    parts: dict                      # site -> {split: dict(X, y, cat, nuis)}
    target_mean: float = 0.0
    target_std: float = 1.0
    n_classes: int = 1
    notes: list = field(default_factory=list)
    cat_levels: list = field(default_factory=list)       # per categorical column: number of full-vocabulary levels incl. the 'unseen' slot (lookup baseline)

    @property
    def d(self):
        return len(self.feature_names)


def prepare(tables, spec):
    task = infer_task(tables, spec.target) if spec.task == "auto" else spec.task
    numeric, categorical, excluded = column_roles(tables, spec)
    sites = list(tables)
    splits = {s: split_indices(tables[s], spec, s) for s in sites}
    pooled_train = pd.concat([tables[s].iloc[splits[s]["train"]] for s in sites], ignore_index=True)
    notes = [f"Excluded columns: {', '.join(f'{c} ({r})' for c, r in excluded.items())}"] if excluded else []
    # numeric: median fill + scaler from pooled train rows; indicator for columns with more than 1% missing
    stats = {}
    for c in numeric:
        col = pd.to_numeric(pooled_train[c], errors="coerce")
        med = float(col.median()) if col.notna().any() else 0.0
        col = col.fillna(med)
        sd = float(col.std())
        stats[c] = (med, float(col.mean()), sd if sd > 1e-8 else 1.0, bool(pooled_train[c].isna().mean() > 0.01))
    # categorical vocabularies from pooled train rows
    vocab = {}
    for c in categorical:
        vc = pooled_train[c].astype(str).where(pooled_train[c].notna(), MISSING).value_counts()
        keep = [v for v in vc.index if vc[v] >= MIN_LEVEL_COUNT and v != MISSING][:MAX_LEVELS]
        vocab[c] = keep + ([MISSING] if MISSING in vc.index else []) + [OTHER]
    for c in categorical:
        n_all = int(pooled_train[c].nunique(dropna=True))
        n_kept = len([v for v in vocab[c] if v not in (OTHER, MISSING)])
        if n_all > n_kept:
            notes.append(f"Column '{c}' has {n_all} levels; the model sees the {n_kept} most common (the rest are pooled as 'other'), while the lookup baseline can use every level seen at least twice. A lookup that beats the model may simply see more detail.")
    names = list(numeric) + [f"{c}__missing" for c in numeric if stats[c][3]] + [f"{c}={v}" for c in categorical for v in vocab[c]]
    if task == "classification":
        classes = sorted({str(v) for t in tables.values() for v in t[spec.target].dropna().unique()})
        cidx = {c: i for i, c in enumerate(classes)}
        tm, ts = 0.0, 1.0
    else:
        classes, cidx = [], {}
        tgt = pd.to_numeric(pooled_train[spec.target], errors="coerce").dropna()
        tm, ts = float(tgt.mean()), float(tgt.std()) or 1.0
    vindex = {c: {v: i for i, v in enumerate(vocab[c])} for c in categorical}
    # full-cardinality vocabulary for the lookup baseline only (the model's one-hot uses the capped vocabulary above): every level seen at least twice
    fvocab = {}
    for c in categorical:
        vc = pooled_train[c].astype(str).where(pooled_train[c].notna(), MISSING).value_counts()
        fvocab[c] = {v: i for i, v in enumerate([v for v in vc.index if vc[v] >= 2][:5000])}

    def encode(df):
        df = df[df[spec.target].notna()]
        cols, codes = [], []
        for c in numeric:
            raw = pd.to_numeric(df[c], errors="coerce")
            cols.append(((raw.fillna(stats[c][0]) - stats[c][1]) / stats[c][2]).to_numpy(np.float32))
        for c in numeric:
            if stats[c][3]:
                cols.append(pd.to_numeric(df[c], errors="coerce").isna().to_numpy(np.float32))
        for c in categorical:
            sv = df[c].astype(str).where(df[c].notna(), MISSING)
            ci = sv.map(lambda v, c=c: vindex[c].get(v, vindex[c][OTHER])).to_numpy(np.int32)
            codes.append(sv.map(lambda v, c=c: fvocab[c].get(v, len(fvocab[c]))).to_numpy(np.int32))
            oh = np.zeros((len(df), len(vocab[c])), np.float32)
            oh[np.arange(len(df)), ci] = 1
            cols.append(oh)
        X = np.column_stack(cols) if cols else np.zeros((len(df), 0), np.float32)
        if task == "classification":
            y = df[spec.target].astype(str).map(cidx).to_numpy(np.int64)
        else:
            y = ((pd.to_numeric(df[spec.target], errors="coerce") - tm) / ts).to_numpy(np.float64)
        nuis = None
        if spec.nuis_cols and task == "classification":
            nuis = np.column_stack([pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy(float) for c in spec.nuis_cols])
        return dict(X=X, y=y, cat=np.column_stack(codes) if codes else np.zeros((len(df), 0), np.int32), nuis=nuis)

    parts = {}
    for s in sites:
        parts[s] = {}
        for name, ix in splits[s].items():
            parts[s][name] = encode(tables[s].iloc[ix]) if len(ix) else None
    if not names:
        raise ValueError("no usable feature columns")
    return Prepared(task=task, classes=classes, feature_names=names, cat_names=list(categorical), sites=sites, parts=parts,
                    target_mean=tm, target_std=ts, n_classes=len(classes) if task == "classification" else 1, notes=notes,
                    cat_levels=[len(fvocab[c]) + 1 for c in categorical])


# ---------------------------------------------------------------- profile (heterogeneity fingerprint)
def profile(tables, spec):
    task = infer_task(tables, spec.target) if spec.task == "auto" else spec.task
    numeric, categorical, _ = column_roles(tables, spec)
    sites = list(tables)
    sizes = np.array([len(tables[s]) for s in sites], float)
    pooled = pd.concat(tables.values(), ignore_index=True)
    rows = []
    if task == "classification":
        classes = sorted({str(v) for v in pooled[spec.target].dropna().unique()})
        pool_share = pooled[spec.target].astype(str).value_counts(normalize=True).reindex(classes).fillna(0).to_numpy()
    else:
        pool_mean, pool_sd = float(pd.to_numeric(pooled[spec.target], errors="coerce").mean()), float(pd.to_numeric(pooled[spec.target], errors="coerce").std()) or 1.0
    pool_mu = {c: (float(pd.to_numeric(pooled[c], errors="coerce").mean()), float(pd.to_numeric(pooled[c], errors="coerce").std()) or 1.0) for c in numeric}
    pool_cat = {c: pooled[c].astype(str).value_counts(normalize=True) for c in categorical[:20]}
    label_dist, cov_shift = [], []
    for s in sites:
        t = tables[s]
        row = dict(site=s, n=len(t))
        if task == "classification":
            sh = t[spec.target].astype(str).value_counts(normalize=True).reindex(classes).fillna(0).to_numpy()
            row["label_share"] = [float(x) for x in sh]
            row["label_tv"] = float(0.5 * np.abs(sh - pool_share).sum())
            label_dist.append(row["label_tv"])
        else:
            tv = pd.to_numeric(t[spec.target], errors="coerce")
            row["target_mean"], row["target_sd"] = float(tv.mean()), float(tv.std())
            row["target_shift"] = float((tv.mean() - pool_mean) / pool_sd)
            label_dist.append(abs(row["target_shift"]))
        smd = [abs(float(pd.to_numeric(t[c], errors="coerce").mean()) - pool_mu[c][0]) / pool_mu[c][1] for c in numeric] if numeric else []
        tvd = [0.5 * float(np.abs(t[c].astype(str).value_counts(normalize=True).reindex(pool_cat[c].index).fillna(0) - pool_cat[c]).sum()) for c in pool_cat]
        row["feature_shift"] = float(np.nanmean(smd + tvd)) if (smd or tvd) else 0.0
        cov_shift.append(row["feature_shift"])
        rows.append(row)
    gini = float(np.abs(sizes[:, None] - sizes[None, :]).sum() / (2 * len(sizes) ** 2 * sizes.mean())) if len(sizes) else 0.0
    summary = dict(task=task, n_sites=len(sites), n_rows=int(sizes.sum()), size_ratio_max_min=float(sizes.max() / max(sizes.min(), 1)), size_gini=gini,
                   label_shift_mean=float(np.mean(label_dist)), feature_shift_mean=float(np.mean(cov_shift)),
                   sites_missing_classes=int(sum(1 for r in rows if task == "classification" and min(r["label_share"]) == 0)))
    if task == "regression":
        site_means = np.array([r["target_mean"] for r in rows])
        summary["between_site_variance_share"] = float(np.average((site_means - pool_mean) ** 2, weights=sizes) / pool_sd ** 2)
    if task == "classification":
        summary["classes"] = classes
    return dict(summary=summary, sites=rows)


def jsonable(o):
    return json.loads(json.dumps(o, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
