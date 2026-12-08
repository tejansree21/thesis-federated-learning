"""Training and evaluation core of the workbench. Uses the real fedplug Strategy and FedClient objects (no re-implementation of any mechanism).

Primary metric is lower-is-better everywhere: classification = error rate (1 - accuracy), regression = RMSE in the target's own units.
Per-site results are kept (sufficient statistics) so the analysis can macro-average over sites, find the worst site, and bootstrap over sites;
row-level losses are kept for the fixed test rows so a row bootstrap is possible when there are too few sites for a site bootstrap.
"""
import json
import os
import time

import numpy as np

from . import data as D
from fedplug.adapters.linear import LinearClfClient, LinearRegClient, init_linear
from fedplug.adapters.mlp import MLPClient, init_mlp
from fedplug.adapters.mlp_reg import MLPRegClient
from fedplug.core import all_finite
from fedplug.strategies import Adaptive, AgentPolicy, ConfoundAware, FedAvg, FedPer, FedProx, Scaffold
from fedplug.types import FitConfig

MECHANISMS = {
    "fedavg": "FedAvg", "fedprox": "FedProx", "adaptive": "Adaptive weighting", "agent": "Agent policy",
    "fedper": "FedPer (personalised head)", "scaffold": "SCAFFOLD",
    "confound_thesis": "Confound-aware (thesis rule)", "confound_cc": "Confound-aware (chance-corrected, experimental)"}
FAMILY = {"fedavg": "fedavg", "fedprox": "fedavg", "adaptive": "fedavg", "agent": "fedavg", "confound_thesis": "fedavg", "confound_cc": "fedavg",
          "fedper": "fedper", "scaffold": "scaffold"}
LR_GRID = [0.01, 0.03, 0.1, 0.3]
ROUND_MULT = [1, 3, 10]


def available(model, task, has_nuis):
    out = ["fedavg", "fedprox", "adaptive", "agent", "scaffold"]
    if model == "mlp":
        out.append("fedper")
    if task == "classification" and has_nuis:
        out += ["confound_thesis", "confound_cc"]
    return out


def make_strategy(name, mu, sites):
    return {"fedavg": FedAvg, "fedprox": lambda: FedProx(mu), "adaptive": lambda: Adaptive(mu), "agent": lambda: AgentPolicy({s: s for s in sites}, mu),
            "fedper": FedPer, "scaffold": Scaffold, "confound_thesis": lambda: ConfoundAware(mu, "legacy"),
            "confound_cc": lambda: ConfoundAware(mu, "chance_corrected")}[name]()


def client_class(model, task):
    return {("mlp", "classification"): MLPClient, ("mlp", "regression"): MLPRegClient,
            ("linear", "classification"): LinearClfClient, ("linear", "regression"): LinearRegClient}[(model, task)]


def init_weights(prep, cfg, seed, uploaded=None):
    if uploaded is not None:
        return [np.asarray(a, float).copy() for a in uploaded]
    k = prep.n_classes
    return init_mlp(prep.d, cfg["hidden"], k, seed=seed) if cfg["model"] == "mlp" else init_linear(prep.d, k, seed=seed)


def expected_shapes(prep, cfg):
    k = prep.n_classes
    return [(prep.d, cfg["hidden"]), (cfg["hidden"],), (cfg["hidden"], k), (k,)] if cfg["model"] == "mlp" else [(prep.d, k), (k,)]


def check_weights(weights, prep, cfg):
    """Returns (ok, message). The message says exactly which shapes were expected, in tensor order."""
    exp = expected_shapes(prep, cfg)
    got = [tuple(np.asarray(w).shape) for w in weights]
    if got == exp:
        return True, "weights match the expected shapes"
    return False, (f"uploaded tensors have shapes {got} but a {cfg['model']} model on these {prep.d} features needs {exp}. "
                   f"(The feature layout is listed in the inspect response; the hidden size is a run setting.)")


def build_clients(prep, cfg):
    cls, out = client_class(cfg["model"], prep.task), {}
    for s in prep.sites:
        tr, va = prep.parts[s]["train"], prep.parts[s]["val"]
        if tr is None or len(tr["y"]) == 0:
            continue
        out[s] = cls(s, tr["X"], tr["y"], None if va is None else va["X"], None if va is None else va["y"], nuis=tr["nuis"], batch=cfg["batch"])
    return out


# ------------------------------------------------------------------ evaluation
def _stats(task, pred, y, tstd):
    if task == "classification":
        err = (pred.argmax(1) != y)
        ll = -np.log(np.clip(pred[np.arange(len(y)), y], 1e-12, None))
        return dict(n=int(len(y)), err=int(err.sum()), ll=float(ll.sum())), err.astype(float)
    e = pred - y
    return dict(n=int(len(y)), sse=float((e ** 2).sum()), sae=float(np.abs(e).sum()), sy=float(y.sum()), sy2=float((y ** 2).sum())), e ** 2


def evaluate(prep, predict, which):
    """predict(site, X) -> predictions. which: 'test' or 'unseen'. Returns (per_site stats dict, row-level losses over sites in order)."""
    per, rows = {}, []
    for s in prep.sites:
        part = prep.parts[s][which]
        if part is None or len(part["y"]) == 0:
            continue
        st, rl = _stats(prep.task, predict(s, part["X"]), part["y"], prep.target_std)
        per[s] = st
        rows.append(rl)
    return per, (np.concatenate(rows) if rows else np.array([]))


def site_primary(task, st, tstd):
    if task == "classification":
        return st["err"] / st["n"]
    return float(np.sqrt(st["sse"] / st["n"]) * tstd)


def pooled_primary(task, per, tstd):
    n = sum(v["n"] for v in per.values())
    if not n:
        return float("nan")
    if task == "classification":
        return sum(v["err"] for v in per.values()) / n
    return float(np.sqrt(sum(v["sse"] for v in per.values()) / n) * tstd)


def summarise(prep, per):
    """Macro (over sites with at least MIN_TEST_ROWS_MACRO rows), pooled, worst site and secondary metrics."""
    t = prep.task
    ok = {s: v for s, v in per.items() if v["n"] >= D.MIN_TEST_ROWS_MACRO}
    prim = {s: site_primary(t, v, prep.target_std) for s, v in per.items()}
    out = dict(macro=float(np.mean([prim[s] for s in ok])) if ok else float("nan"), pooled=pooled_primary(t, per, prep.target_std),
               worst=float(max(prim[s] for s in ok)) if ok else float("nan"), worst_site=(max(ok, key=lambda s: prim[s]) if ok else None),
               per_site={s: dict(n=per[s]["n"], primary=prim[s]) for s in per}, n_sites_macro=len(ok), target_std=prep.target_std)
    n = sum(v["n"] for v in per.values())
    if t == "classification":
        out["secondary"] = dict(log_loss=float(sum(v["ll"] for v in per.values()) / n))
    else:
        sse, sae, sy, sy2 = (sum(v[k] for v in per.values()) for k in ("sse", "sae", "sy", "sy2"))
        var = sy2 / n - (sy / n) ** 2
        out["secondary"] = dict(mae=float(sae / n * prep.target_std), r2=float(1 - (sse / n) / var) if var > 1e-12 else None)
    return out


# ------------------------------------------------------------------ baselines
def fit_baselines(prep):
    """Trivial predictor and the best single-categorical-column lookup table, both from pooled TRAIN rows; the better on pooled VALIDATION is 'the bar'."""
    t = prep.task
    tr = [prep.parts[s]["train"] for s in prep.sites if prep.parts[s]["train"] is not None]
    va = [prep.parts[s]["val"] for s in prep.sites if prep.parts[s]["val"] is not None and len(prep.parts[s]["val"]["y"])]
    ytr = np.concatenate([p["y"] for p in tr])
    k = prep.n_classes
    if t == "classification":
        prior = np.bincount(ytr, minlength=k) / len(ytr)
        const = np.tile(np.eye(k)[prior.argmax()] * 0.98 + 0.02 / k, (1, 1))[0]
        trivial = lambda s, X: np.tile(const, (len(X), 1))      # noqa: E731
    else:
        trivial = lambda s, X: np.zeros(len(X))                   # noqa: E731  (standardised target: its pooled train mean)
    cands = {"trivial (majority class)" if t == "classification" else "trivial (training mean)": (trivial, None)}
    cat_tr = np.vstack([p["cat"] for p in tr]) if prep.cat_names else None
    if cat_tr is not None and len(cat_tr) and va:
        for j, name in enumerate(prep.cat_names):
            nl = prep.cat_levels[j]
            codes = cat_tr[:, j]
            if t == "classification":
                cnt = np.bincount(codes * k + ytr, minlength=nl * k).reshape(nl, k) + 0.5
                tab = cnt / cnt.sum(1, keepdims=True)
            else:
                cnt = np.bincount(codes, minlength=nl)
                tab = (np.bincount(codes, weights=ytr, minlength=nl) + float(ytr.mean())) / (cnt + 1.0)      # shrunk toward the pooled mean by one pseudo-row
            cands[f"lookup on {name}"] = (None, (j, tab))
    return cands, ytr


def predict_lookup(prep, tab, j, part):
    codes = np.clip(part["cat"][:, j], 0, len(tab) - 1)
    return tab[codes]


def baseline_predictors(prep):
    """name -> predict(site, which, part) closures plus the name of the bar chosen on validation."""
    cands, _ = fit_baselines(prep)
    preds = {}
    for name, (fn, spec) in cands.items():
        if spec is None:
            preds[name] = (lambda part, fn=fn: fn(None, part["X"]))
        else:
            j, tab = spec
            preds[name] = (lambda part, j=j, tab=tab: predict_lookup(prep, tab, j, part))
    val_scores = {}
    for name, f in preds.items():
        per = {}
        for s in prep.sites:
            part = prep.parts[s]["val"]
            if part is not None and len(part["y"]):
                per[s] = _stats(prep.task, f(part), part["y"], prep.target_std)[0]
        val_scores[name] = pooled_primary(prep.task, per, prep.target_std) if per else float("inf")
    bar = min(val_scores, key=val_scores.get)
    return preds, bar, val_scores


def eval_part_predictor(prep, f, which):
    per, rows = {}, []
    for s in prep.sites:
        part = prep.parts[s][which]
        if part is None or len(part["y"]) == 0:
            continue
        st, rl = _stats(prep.task, f(part), part["y"], prep.target_std)
        per[s] = st
        rows.append(rl)
    return per, (np.concatenate(rows) if rows else np.array([]))


# ------------------------------------------------------------------ training
def fed_train(prep, cfg, method, lr, rounds, seed, init, checkpoints=(), on_ckpt=None, clients=None):
    """Same loop as fedplug.simulate.simulate, with callbacks at checkpoint rounds. Returns (weights, clients, ok)."""
    clients = clients or build_clients(prep, cfg)
    for c in clients.values():
        c.reset()
    strat = make_strategy(method, cfg["mu"], list(clients))
    strat.start({c.id: c.n_examples for c in clients.values()}, init)
    weights = [a.copy() for a in init]
    for r in range(1, rounds + 1):
        sel = strat.select(r)
        fc = strat.configure_fit(r, FitConfig(round=r, epochs=cfg["epochs"], lr=lr, seed=seed + 1))
        results = [clients[i].fit(weights, fc) for i in sel]
        weights = strat.aggregate(r, weights, results)
        if not all_finite(weights):
            return weights, clients, False
        if r in checkpoints and on_ckpt:
            on_ckpt(r, [a.copy() for a in weights], clients)
    return weights, clients, True


def global_predict(clients, weights, personalised=False):
    def f(site, X):
        return clients[site].predict(weights, X, personalised=personalised)
    return f


def val_macro(prep, predict):
    per, _ = evaluate(prep, predict, "val")
    ok = {s: v for s, v in per.items() if v["n"] >= 5}
    return float(np.mean([site_primary(prep.task, v, prep.target_std) for v in ok.values()])) if ok else float("nan")


def train_pooled(prep, cfg, lr, epochs, seed, init):
    tr = [prep.parts[s]["train"] for s in prep.sites if prep.parts[s]["train"] is not None and len(prep.parts[s]["train"]["y"])]
    va = [prep.parts[s]["val"] for s in prep.sites if prep.parts[s]["val"] is not None and len(prep.parts[s]["val"]["y"])]
    cls = client_class(cfg["model"], prep.task)
    c = cls("pooled", np.vstack([p["X"] for p in tr]), np.concatenate([p["y"] for p in tr]),
            np.vstack([p["X"] for p in va]) if va else None, np.concatenate([p["y"] for p in va]) if va else None, batch=cfg["batch"])
    w = c.fit(init, FitConfig(epochs=epochs, lr=lr, seed=seed + 1, round=1)).weights
    return c, w


def train_local(prep, cfg, lr, epochs, seed, init):
    clients = build_clients(prep, cfg)
    ws = {s: c.fit(init, FitConfig(epochs=epochs, lr=lr, seed=seed + 1, round=1)).weights for s, c in clients.items()}
    return clients, ws


def run_method(prep, cfg, name, seed, lr, rounds, uploaded=None):
    """One (method, seed): train and evaluate on the fixed test rows. Returns a JSON-able dict plus the row-level loss arrays."""
    init = init_weights(prep, cfg, seed, uploaded)
    which = ["test"] + (["unseen"] if any(prep.parts[s]["unseen"] is not None for s in prep.sites) else [])
    res, rows, status = {}, {}, "ok"
    if name in ("trivial", "lookup"):
        raise ValueError("baselines are evaluated by run_baselines")
    if name == "centralised":
        c, w = train_pooled(prep, cfg, lr, cfg["rounds"] * cfg["epochs"], seed, init)
        ok = all_finite(w)
        pred = (lambda s, X: c.predict(w, X)) if ok else None
    elif name == "local":
        clients, ws = train_local(prep, cfg, lr, cfg["rounds"] * cfg["epochs"], seed, init)
        ok = all(all_finite(w) for w in ws.values())
        pred = (lambda s, X: clients[s].predict(ws[s], X)) if ok else None
    else:
        w, clients, ok = fed_train(prep, cfg, name, lr, rounds, seed, init)
        pred = global_predict(clients, w, personalised=(name == "fedper")) if ok else None
    if not ok:
        return dict(status="diverged"), {}
    for wh in which:
        per, rl = evaluate(prep, pred, wh)
        res[wh], rows[wh] = summarise(prep, per), rl
    return dict(status=status, lr=lr, rounds=rounds, results=res), rows


def estimate_round_seconds(prep, cfg, rounds=2):
    t0 = time.time()
    init = init_weights(prep, cfg, 0)
    fed_train(prep, cfg, "fedavg", cfg["lr"], rounds, 0, init)
    return (time.time() - t0) / rounds
