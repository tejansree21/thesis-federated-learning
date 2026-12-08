import io
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wb import data as D  # noqa: E402


def make_tables(task="classification", n_sites=5, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for s in range(n_sites):
        n = 150 + 40 * s
        x1, x2 = rng.normal(s * 0.3, 1, n), rng.normal(0, 1, n)
        cat = rng.choice(["a", "b", "c", "d"], n, p=[0.4, 0.3, 0.2, 0.1])
        grp = rng.choice([f"g{i}" for i in range(6)], n)
        lin = x1 + 0.5 * x2 + (cat == "a") * 1.0
        df = pd.DataFrame(dict(x1=x1, x2=x2, cat=cat, grp=grp, ident=[f"id{s}_{i}" for i in range(n)]))
        df["y"] = (lin > np.median(lin)).astype(int) if task == "classification" else lin + 0.1 * rng.normal(size=n)
        df.loc[rng.choice(n, 20, replace=False), "x2"] = np.nan
        out[f"site{s}"] = df
    return out


def csv_files(tables):
    return [(f"{k}.csv", v.to_csv(index=False).encode()) for k, v in tables.items()]


def test_load_tables_per_file_and_single_table_with_site_column():
    tabs = make_tables()
    assert list(D.load_tables(csv_files(tabs))) == list(tabs)
    one = pd.concat([t.assign(site=k) for k, t in tabs.items()])
    loaded = D.load_tables([("all.csv", one.to_csv(index=False).encode())], site_col="site")
    assert sorted(loaded) == sorted(tabs) and "site" not in loaded["site0"].columns


def test_contract_flags_schema_mismatch_and_missing_target():
    tabs = make_tables()
    tabs["site1"] = tabs["site1"].drop(columns=["x1"])
    chk = {c["id"]: c for c in D.contract_checks(tabs, D.Spec(target="y"))}
    assert chk["schema"]["status"] == "fail"
    tabs2 = make_tables()
    tabs2["site2"] = tabs2["site2"].rename(columns={"y": "z"})
    assert any(c["status"] == "fail" for c in D.contract_checks(tabs2, D.Spec(target="y")))


def test_task_inference_and_id_columns_excluded():
    assert D.infer_task(make_tables("classification"), "y") == "classification"
    assert D.infer_task(make_tables("regression"), "y") == "regression"
    num, cat, excl = D.column_roles(make_tables(), D.Spec(target="y", group_col="grp"))
    assert "ident" in excl and set(num) == {"x1", "x2"} and cat == ["cat"]


def test_prepare_fits_preprocessing_on_training_rows_only_and_shapes_are_consistent():
    tabs = make_tables()
    spec = D.Spec(target="y", group_col="grp")
    p = D.prepare(tabs, spec)
    assert p.task == "classification" and p.n_classes == 2 and p.d == len(p.feature_names)
    for s in p.sites:
        for part in p.parts[s].values():
            if part is not None:
                assert part["X"].shape[1] == p.d and len(part["y"]) == len(part["X"])
    # scaler is fitted on the pooled train rows: that pooled column has mean ~0 and std ~1
    tr = np.vstack([p.parts[s]["train"]["X"] for s in p.sites])
    assert abs(tr[:, 0].mean()) < 1e-3 and abs(tr[:, 0].std() - 1) < 1e-2
    assert any("x2__missing" == n for n in p.feature_names)         # 20 of ~150 missing per site, above 1%


def test_group_holdout_keeps_whole_groups_out_of_training():
    tabs = make_tables()
    spec = D.Spec(target="y", group_col="grp")
    for s, df in tabs.items():
        sp = D.split_indices(df, spec, s)
        un, tr = set(df.iloc[sp["unseen"]].grp), set(df.iloc[np.concatenate([sp["train"], sp["val"], sp["test"]])].grp)
        assert un and not (un & tr)
        allix = np.concatenate([sp[k] for k in sp])
        assert len(allix) == len(set(allix)) == len(df)


def test_regression_target_is_standardised_and_profile_reports_shift():
    tabs = make_tables("regression")
    p = D.prepare(tabs, D.Spec(target="y"))
    ytr = np.concatenate([p.parts[s]["train"]["y"] for s in p.sites])
    assert abs(ytr.mean()) < 1e-6 and abs(ytr.std() - 1) < 0.05
    pr = D.profile(tabs, D.Spec(target="y"))
    assert pr["summary"]["task"] == "regression" and pr["summary"]["n_sites"] == 5 and 0 <= pr["summary"]["between_site_variance_share"] <= 1
    assert pr["summary"]["feature_shift_mean"] > 0


def test_split_is_deterministic():
    tabs = make_tables()
    a = D.split_indices(tabs["site0"], D.Spec(target="y"), "site0")
    b = D.split_indices(tabs["site0"], D.Spec(target="y"), "site0")
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_code_like_numeric_columns_are_flagged():
    tabs = make_tables()
    rng = np.random.default_rng(0)
    for t in tabs.values():
        t["drg"] = rng.integers(1, 400, len(t))            # a whole-number code read as a number
    chk = {c["id"]: c for c in D.contract_checks(tabs, D.Spec(target="y", group_col="grp", drop_cols=["ident"]))}
    assert chk["codes"]["status"] == "warn" and "drg" in chk["codes"]["detail"]
    ok = {c["id"] for c in D.contract_checks(make_tables(), D.Spec(target="y", group_col="grp", drop_cols=["ident"]))}
    assert "codes" not in ok
