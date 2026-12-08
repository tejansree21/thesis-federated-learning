"""End-to-end: synthetic sites -> run_job -> results.json with sensible content. Small and quick (quick mode, 2 seeds)."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wb import job  # noqa: E402


def write_session(tmp_path, task="classification", n_sites=4, extra_cfg=None, weights=None):
    rng = np.random.default_rng(3)
    d = tmp_path / "sess"
    (d / "files").mkdir(parents=True)
    for s in range(n_sites):
        n = 260 + 30 * s
        x1, x2 = rng.normal(size=n), rng.normal(size=n)
        cat = rng.choice(["a", "b", "c"], n)
        lin = x1 + 0.7 * x2 + (cat == "a") * 1.2 + 0.5 * s
        df = pd.DataFrame(dict(x1=x1, x2=x2, cat=cat))
        df["y"] = (lin + 0.3 * rng.normal(size=n) > 0.5).astype(int) if task == "classification" else lin + 0.2 * rng.normal(size=n)
        df.to_csv(d / "files" / f"site{s}.csv", index=False)
    cfg = dict(spec=dict(target="y"), model="mlp", hidden=8, rounds=5, epochs=1, seeds=2, tune=False, lr=0.1, batch=32)
    cfg.update(extra_cfg or {})
    json.dump(cfg, open(d / "config.json", "w"))
    if weights is not None:
        np.savez(d / "weights.npz", **{f"w{i}": a for i, a in enumerate(weights)})
    return str(d)


@pytest.mark.parametrize("task,model", [("classification", "mlp"), ("regression", "mlp"), ("classification", "linear"), ("regression", "linear")])
def test_job_runs_end_to_end(tmp_path, task, model):
    sd = write_session(tmp_path, task, extra_cfg=dict(model=model))
    job.run_job(sd)
    res = json.load(open(os.path.join(sd, "results.json")))
    meta, M = res["meta"], res["methods"]
    assert meta["task"] == task and meta["n_sites"] == 4 and meta["bar"] in ("trivial", "lookup")
    for m in ("fedavg", "fedprox", "scaffold", "centralised", "local", "trivial"):
        assert m in M and M[m]["status"] == "ok" and np.isfinite(M[m]["test"]["macro_mean"]), m
    assert ("fedper" in M) == (model == "mlp")
    assert res["verdict"]["headline"] and res["verdict"]["not_to_conclude"]
    assert any(k.startswith("fedavg|") for k in res["comparisons"])
    assert json.load(open(os.path.join(sd, "job", "progress.json")))["status"] == "done"


def test_wrong_weight_shapes_are_refused_with_expected_shapes(tmp_path):
    sd = write_session(tmp_path, weights=[np.zeros((3, 8)), np.zeros(8), np.zeros((8, 2)), np.zeros(2)])
    with pytest.raises(ValueError, match="needs"):
        job.run_job(sd)
    p = json.load(open(os.path.join(sd, "job", "progress.json")))
    assert p["status"] == "error" and "shapes" in p["message"]


def test_uploaded_weights_with_matching_shapes_are_used(tmp_path):
    sd0 = write_session(tmp_path)
    job.run_job(sd0)
    d = len(json.load(open(os.path.join(sd0, "results.json")))["meta"]["feature_names"])
    rng = np.random.default_rng(0)
    w = [rng.normal(size=(d, 8)) * 0.1, np.zeros(8), rng.normal(size=(8, 2)) * 0.1, np.zeros(2)]
    sd = write_session(tmp_path / "w", weights=w)
    job.run_job(sd)
    assert json.load(open(os.path.join(sd, "results.json")))["meta"]["uploaded_weights"] is True
