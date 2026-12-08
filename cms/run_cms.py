"""CMS Medicare inpatient payments: federated-mechanism comparison on fedplug (numpy MLP regression adapter). CPU only.

Pre-registered design: cms/PREREGISTRATION.md (written and committed before any result was produced). One run = (feature set, seed);
each writes cms/results/run_<set>_s<seed>.json and is skipped if it exists, so re-running resumes. Clients = US states (51).
Per state and seed: 20% of hospitals (at least 1) are held out entirely (T2, unseen hospitals); of the remaining hospitals' DY2023
rows, 15% are the T1 (seen hospitals) test rows and 10% of the rest are a local validation set (used only by Adaptive weighting and
lr selection); the rest train. T3 = DY2024 rows of the hospitals that are in the federation (temporal drift). Nothing from any test
set reaches training, aggregation weights, or hyperparameter choice.
usage: python run_cms.py [--sets A A_state B] [--seeds 0 1 2 3 4] [--lr-only] [--bench]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from fedplug.adapters.mlp import init_mlp  # noqa: E402
from fedplug.adapters.mlp_reg import MLPRegClient  # noqa: E402
from fedplug.core import stable_seed  # noqa: E402
from fedplug.simulate import simulate  # noqa: E402
from fedplug.strategies import Adaptive, AgentPolicy, FedAvg, FedPer, FedProx, Scaffold  # noqa: E402
from fedplug.types import FitConfig  # noqa: E402

PREP = os.path.join(HERE, "..", "cms_data", "prepared")
RES = os.path.join(HERE, "results")
HIDDEN, BATCH, ROUNDS, EPOCHS, MU = 64, 64, 30, 2, 0.01
LR_GRID = [0.01, 0.03, 0.1]
TEST_HOSP_FRAC, TEST_ROW_FRAC, VAL_ROW_FRAC = 0.20, 0.15, 0.10
REGION = {}
for reg, sts in {"Northeast": "CT ME MA NH RI VT NJ NY PA", "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
                 "South": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX", "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA"}.items():
    for s in sts.split():
        REGION[s] = reg
METHODS = ["fedavg", "fedprox", "adaptive", "agent", "fedper", "scaffold"]


def load():
    card = json.load(open(os.path.join(PREP, "data_card.json")))
    z23, z24 = (dict(np.load(os.path.join(PREP, f"cms_{y}.npz"), allow_pickle=False)) for y in (2023, 2024))
    return card, z23, z24


def features(z, card, fs):
    nd, nr, ns = card["n_drg_vocab"] + 1, len(card["ruca_values"]), len(card["states"])
    cols = [np.eye(nd, dtype=np.float32)[z["drg"]], z["log_dschrgs"][:, None], np.eye(nr, dtype=np.float32)[z["ruca"]]]
    if fs == "A_state":
        cols.append(np.eye(ns, dtype=np.float32)[z["state"]])
    if fs == "B":
        cols.append(z["log_charge"][:, None])
    return np.hstack(cols)


def make_split(seed, z23, z24, card):
    """Per state: train / val / t1 / t2 row indices into the 2023 arrays, and t3 row indices into the 2024 arrays."""
    out = {}
    code23, code24 = z23["hospital_codes"], z24["hospital_codes"]
    for si, st in enumerate(card["states"]):
        rows = np.where(z23["state"] == si)[0]
        hosp = np.unique(z23["hospital"][rows])
        hosp = hosp[np.random.default_rng(stable_seed("hosp", st, seed)).permutation(len(hosp))]
        k = max(1, int(round(TEST_HOSP_FRAC * len(hosp))))
        unseen, fed = hosp[:k], hosp[k:]
        is_unseen = np.isin(z23["hospital"][rows], unseen)
        t2, rest = rows[is_unseen], rows[~is_unseen]
        rest = rest[np.random.default_rng(stable_seed("rows", st, seed)).permutation(len(rest))]
        n1 = int(round(TEST_ROW_FRAC * len(rest)))
        t1, rest = rest[:n1], rest[n1:]
        nv = int(round(VAL_ROW_FRAC * len(rest)))
        val, tr = rest[:nv], rest[nv:]
        rows24 = np.where(z24["state"] == si)[0]
        t3 = rows24[np.isin(code24[z24["hospital"][rows24]], code23[fed])]
        out[st] = dict(train=tr, val=val, t1=t1, t2=t2, t3=t3, n_unseen=int(len(unseen)), n_fed=int(len(fed)))
    return out


def cell(pred, y):
    e = pred - y
    return [int(len(y)), float((e ** 2).sum()), float(np.abs(e).sum()), float(y.sum()), float((y ** 2).sum())]


def evaluate(predict_fn, split, X23, y23, X24, y24, card):
    """predict_fn(state, X) -> standardised predictions. Returns {test: {state: [n, sse, sae, sum_y, sum_y2]}}."""
    res = {"T1": {}, "T2": {}, "T3": {}}
    for st in card["states"]:
        sp = split[st]
        for name, (X, y, ix) in {"T1": (X23, y23, sp["t1"]), "T2": (X23, y23, sp["t2"]), "T3": (X24, y24, sp["t3"])}.items():
            if len(ix):
                res[name][st] = cell(predict_fn(st, X[ix]), y[ix])
    return res


def build_clients(split, X23, y23, card):
    return {st: MLPRegClient(st, X23[split[st]["train"]], y23[split[st]["train"]], X23[split[st]["val"]], y23[split[st]["val"]], batch=BATCH)
            for st in card["states"]}


def strategy(name):
    return dict(fedavg=FedAvg, fedprox=lambda: FedProx(MU), adaptive=lambda: Adaptive(MU), agent=lambda: AgentPolicy(dict(REGION), MU),
                fedper=FedPer, scaffold=Scaffold)[name]()


def run_one(fs, seed, lr, card, z23, z24, only=None, log=print):
    X23, X24 = features(z23, card, fs), features(z24, card, fs)
    y23, y24 = z23["y"].astype(float), z24["y"].astype(float)
    split = make_split(seed, z23, z24, card)
    init = init_mlp(X23.shape[1], HIDDEN, 1, seed=seed)
    out = {"feature_set": fs, "seed": seed, "lr": lr, "n_features": int(X23.shape[1]), "rounds": ROUNDS, "epochs": EPOCHS, "methods": {},
           "timing_s": {}, "split": {st: dict(train=len(sp["train"]), val=len(sp["val"]), t1=len(sp["t1"]), t2=len(sp["t2"]), t3=len(sp["t3"]),
                                              unseen_hospitals=sp["n_unseen"], federation_hospitals=sp["n_fed"]) for st, sp in split.items()}}
    clients = build_clients(split, X23, y23, card)
    ev = lambda pf: evaluate(pf, split, X23, y23, X24, y24, card)  # noqa: E731
    cfgseed = seed + 1                                        # 0 is reserved for the live demo's batch order
    want = lambda m: only is None or m in only                # noqa: E731
    tr_all = np.concatenate([split[s]["train"] for s in card["states"]])

    if want("drg_mean"):          # not a learner: per-DRG mean of the pooled training rows, the bar a model must clear to be informative
        nd = card["n_drg_vocab"] + 1
        g = float(y23[tr_all].mean())
        cnt = np.bincount(z23["drg"][tr_all], minlength=nd)
        table = np.where(cnt > 0, np.bincount(z23["drg"][tr_all], weights=y23[tr_all], minlength=nd) / np.maximum(cnt, 1), g)
        out["methods"]["drg_mean"] = ev(lambda st, X: table[X[:, :nd].argmax(1)])
    if want("centralised"):       # pooled data, same optimiser, same number of passes
        t0 = time.time()
        va = np.concatenate([split[s]["val"] for s in card["states"]])
        c = MLPRegClient("pooled", X23[tr_all], y23[tr_all], X23[va], y23[va], batch=BATCH)
        w = c.fit(init, FitConfig(epochs=ROUNDS * EPOCHS, lr=lr, seed=cfgseed, round=1)).weights
        out["methods"]["centralised"] = ev(lambda st, X: c.predict(w, X))
        out["timing_s"]["centralised"] = time.time() - t0
    if want("local"):             # each state alone, same number of passes
        t0 = time.time()
        ws = {st: clients[st].fit(init, FitConfig(epochs=ROUNDS * EPOCHS, lr=lr, seed=cfgseed, round=1)).weights for st in card["states"]}
        out["methods"]["local"] = ev(lambda st, X: clients[st].predict(ws[st], X))
        out["timing_s"]["local"] = time.time() - t0
    for m in METHODS:
        if not want(m):
            continue
        t0 = time.time()
        r = simulate(strategy(m), list(clients.values()), init, rounds=ROUNDS, epochs=EPOCHS, lr=lr, test=None, seed=cfgseed)
        w, pers = r["weights"], m == "fedper"
        out["methods"][m] = {"diverged": True} if r["diverged"] else ev(lambda st, X: clients[st].predict(w, X, personalised=pers))
        out["timing_s"][m] = time.time() - t0
        log(f"  {fs} s{seed} {m}: {out['timing_s'][m]:.0f}s")
    return out


def select_lr(card, z23, z24, log=print):
    """Centralised MLP on the seed-0 split, feature set A; the lr with the lowest pooled local-validation MSE. Frozen for every method."""
    X23, y23 = features(z23, card, "A"), z23["y"].astype(float)
    split = make_split(0, z23, z24, card)
    tr = np.concatenate([split[s]["train"] for s in card["states"]])
    va = np.concatenate([split[s]["val"] for s in card["states"]])
    init = init_mlp(X23.shape[1], HIDDEN, 1, seed=0)
    scores = {}
    for lr in LR_GRID:
        c = MLPRegClient("pooled", X23[tr], y23[tr], X23[va], y23[va], batch=BATCH)
        w = c.fit(init, FitConfig(epochs=ROUNDS * EPOCHS, lr=lr, seed=1, round=1)).weights
        scores[lr] = float(np.mean((c.predict(w, X23[va]) - y23[va]) ** 2))
        log(f"  lr {lr}: validation MSE {scores[lr]:.4f} (standardised units)")
    best = min(scores, key=scores.get)
    json.dump(dict(grid=LR_GRID, val_mse={str(k): v for k, v in scores.items()}, chosen=best), open(os.path.join(RES, "lr_selection.json"), "w"), indent=1)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["A", "A_state", "B"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--lr-only", action="store_true")
    ap.add_argument("--bench", action="store_true", help="time one run of a few methods; writes nothing to results/")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    card, z23, z24 = load()
    if a.bench:
        out = run_one("A", 0, 0.03, card, z23, z24, only={"drg_mean", "centralised", "local", "fedavg", "scaffold"})
        print(json.dumps(out["timing_s"], indent=1))
        return
    lrp = os.path.join(RES, "lr_selection.json")
    lr = json.load(open(lrp))["chosen"] if os.path.exists(lrp) else select_lr(card, z23, z24)
    print("lr (frozen):", lr, flush=True)
    if a.lr_only:
        return
    for seed in a.seeds:
        for fs in a.sets:
            path = os.path.join(RES, f"run_{fs}_s{seed}.json")
            if os.path.exists(path):
                continue
            t0 = time.time()
            out = run_one(fs, seed, lr, card, z23, z24)
            json.dump(out, open(path + ".tmp", "w"))
            os.replace(path + ".tmp", path)
            print(f"[{fs} seed {seed}] done in {time.time() - t0:.0f}s", flush=True)
    print("CMS_RUNS_DONE", flush=True)


if __name__ == "__main__":
    main()
