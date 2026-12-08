"""EXPLORATORY follow-up to the CMS study (design: cms/EXPLORATORY_BUDGET.md, committed before this ran).

Per method, tune the learning rate and the number of rounds on the clients' LOCAL VALIDATION rows (tuning split seed 100, never a test row),
then evaluate the chosen settings on seeds 0-4 with the registered splits and metrics.
usage: python budget_check.py sanity | tune | choose | final | all      (resumable: finished task files are skipped)
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import run_cms as R  # noqa: E402
from fedplug.adapters.mlp import init_mlp  # noqa: E402
from fedplug.adapters.mlp_reg import MLPRegClient  # noqa: E402
from fedplug.core import all_finite  # noqa: E402
from fedplug.types import FitConfig  # noqa: E402

OUT = os.path.join(HERE, "results_budget")
TUNE_SEED = 100
LR_GRID = [0.01, 0.03, 0.1, 0.3]
CKPTS = [30, 100, 300]
SETS = ["A", "B"]
FED = ["fedavg", "fedper", "scaffold"]
SEEDS = [0, 1, 2, 3, 4]
_C = {}


def data():
    if "card" not in _C:
        _C["card"], _C["z23"], _C["z24"] = R.load()
    return _C["card"], _C["z23"], _C["z24"]


def prep(fs, seed):
    card, z23, z24 = data()
    k = (fs, seed)
    if k not in _C:
        if ("X", fs) not in _C:
            _C[("X", fs)] = (R.features(z23, card, fs), R.features(z24, card, fs))
        X23, X24 = _C[("X", fs)]
        _C[k] = dict(X23=X23, X24=X24, y23=z23["y"].astype(float), y24=z24["y"].astype(float), split=R.make_split(seed, z23, z24, card))
    return _C[k]


def val_macro(predict, d, card):
    sd, r = card["scalers"]["log_payment"][1], []
    for st in card["states"]:
        ix = d["split"][st]["val"]
        if len(ix):
            r.append(float(np.sqrt(np.mean((predict(st, d["X23"][ix]) - d["y23"][ix]) ** 2)) * sd))
    return float(np.mean(r))


def fed_train(method, clients, init, lr, rounds, cfgseed, checkpoints, on_ckpt):
    """Same loop as fedplug.simulate.simulate, plus callbacks at the checkpoint rounds. Returns False if the weights went non-finite."""
    for c in clients.values():
        c.reset()
    strat = R.strategy(method)
    strat.start({c.id: c.n_examples for c in clients.values()}, init)
    weights = [a.copy() for a in init]
    from fedplug.types import FitConfig as FC
    for r in range(1, rounds + 1):
        sel = strat.select(r)
        cfg = strat.configure_fit(r, FC(round=r, epochs=R.EPOCHS, lr=lr, seed=cfgseed))
        results = [clients[i].fit(weights, cfg) for i in sel]
        weights = strat.aggregate(r, weights, results)
        if not all_finite(weights):
            return False
        if r in checkpoints:
            on_ckpt(r, [a.copy() for a in weights])
    return True


def task_tune(fs, method, lr):
    path = os.path.join(OUT, f"tune_{fs}_{method}_{lr}.json")
    if os.path.exists(path):
        return path
    card, z23, z24 = data()
    d = prep(fs, TUNE_SEED)
    init = init_mlp(d["X23"].shape[1], R.HIDDEN, 1, seed=TUNE_SEED)
    t0, val = time.time(), {}
    if method == "centralised":
        tr = np.concatenate([d["split"][s]["train"] for s in card["states"]])
        va = np.concatenate([d["split"][s]["val"] for s in card["states"]])
        c = MLPRegClient("pooled", d["X23"][tr], d["y23"][tr], d["X23"][va], d["y23"][va], batch=R.BATCH)
        w = c.fit(init, FitConfig(epochs=R.ROUNDS * R.EPOCHS, lr=lr, seed=TUNE_SEED + 1, round=1)).weights
        val["60ep"] = val_macro(lambda st, X: c.predict(w, X), d, card) if all_finite(w) else None
    else:
        clients = R.build_clients(d["split"], d["X23"], d["y23"], card)
        pers = method == "fedper"

        def cb(r, w):
            val[str(r)] = val_macro(lambda st, X: clients[st].predict(w, X, personalised=pers), d, card)
        ok = fed_train(method, clients, init, lr, max(CKPTS), TUNE_SEED + 1, set(CKPTS), cb)
        for r in CKPTS:
            val.setdefault(str(r), None)
    json.dump(dict(fs=fs, method=method, lr=lr, val_macro_rmse=val, seconds=time.time() - t0), open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    return path


def choose():
    best = {}
    for fs in SETS:
        for method in FED + ["centralised"]:
            cands = []
            for lr in LR_GRID:
                p = os.path.join(OUT, f"tune_{fs}_{method}_{lr}.json")
                for k, v in json.load(open(p))["val_macro_rmse"].items():
                    if v is not None and np.isfinite(v):
                        cands.append((v, lr, k))
            v, lr, k = min(cands)
            best[f"{fs}|{method}"] = dict(lr=lr, rounds=(None if k == "60ep" else int(k)), val_macro_rmse=v, n_candidates=len(cands))
    json.dump(best, open(os.path.join(OUT, "chosen.json"), "w"), indent=1)
    return best


def task_final(fs, seed, method):
    path = os.path.join(OUT, f"final_{fs}_s{seed}_{method}.json")
    if os.path.exists(path):
        return path
    card, z23, z24 = data()
    ch = json.load(open(os.path.join(OUT, "chosen.json")))[f"{fs}|{'centralised' if method == 'central_tuned' else method}"]
    d = prep(fs, seed)
    init = init_mlp(d["X23"].shape[1], R.HIDDEN, 1, seed=seed)
    ev = lambda pf: R.evaluate(pf, d["split"], d["X23"], d["y23"], d["X24"], d["y24"], card)  # noqa: E731
    t0 = time.time()
    if method == "central_tuned":
        tr = np.concatenate([d["split"][s]["train"] for s in card["states"]])
        va = np.concatenate([d["split"][s]["val"] for s in card["states"]])
        c = MLPRegClient("pooled", d["X23"][tr], d["y23"][tr], d["X23"][va], d["y23"][va], batch=R.BATCH)
        w = c.fit(init, FitConfig(epochs=R.ROUNDS * R.EPOCHS, lr=ch["lr"], seed=seed + 1, round=1)).weights
        res = ev(lambda st, X: c.predict(w, X))
    else:
        clients = R.build_clients(d["split"], d["X23"], d["y23"], card)
        box = {}
        ok = fed_train(method, clients, init, ch["lr"], ch["rounds"], seed + 1, {ch["rounds"]}, lambda r, w: box.update(w=w))
        pers = method == "fedper"
        res = ev(lambda st, X: clients[st].predict(box["w"], X, personalised=pers)) if ok else {"diverged": True}
    json.dump(dict(fs=fs, seed=seed, method=method, lr=ch["lr"], rounds=ch["rounds"], result=res, seconds=time.time() - t0), open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    return path


def _w(args):
    kind, a = args
    return (task_tune if kind == "tune" else task_final)(*a)


def pool(tasks, workers=6):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_w, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            f.result()
            print(f"  {i}/{len(tasks)} tasks done ({time.time() - t0:.0f}s)", flush=True)


def sanity():
    """The new loop must reproduce the registered FedAvg numbers exactly (set A, seed 0, lr 0.01, 30 rounds)."""
    os.makedirs(OUT, exist_ok=True)
    card, z23, z24 = data()
    d = prep("A", 0)
    init = init_mlp(d["X23"].shape[1], R.HIDDEN, 1, seed=0)
    clients = R.build_clients(d["split"], d["X23"], d["y23"], card)
    box = {}
    fed_train("fedavg", clients, init, 0.01, 30, 1, {30}, lambda r, w: box.update(w=w))
    new = R.evaluate(lambda st, X: clients[st].predict(box["w"], X), d["split"], d["X23"], d["y23"], d["X24"], d["y24"], card)
    reg = json.load(open(os.path.join(HERE, "results", "run_A_s0.json")))["methods"]["fedavg"]
    worst = max(abs(a - b) for t in new for st in new[t] for a, b in zip(new[t][st], reg[t][st]))
    print("max abs difference vs the registered FedAvg run:", worst)
    assert worst < 1e-6, "the exploratory training loop does not reproduce the registered run"
    print("SANITY_OK")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.makedirs(OUT, exist_ok=True)
    if cmd == "sanity":
        sanity()
        sys.exit()
    if cmd in ("tune", "all"):
        pool([("tune", (fs, m, lr)) for fs in SETS for m in FED + ["centralised"] for lr in LR_GRID])
    if cmd in ("choose", "tune", "all"):
        print(json.dumps(choose(), indent=1), flush=True)
    if cmd in ("final", "all"):
        pool([("final", (fs, s, m)) for s in SEEDS for fs in SETS for m in FED + ["central_tuned"]])
        print("BUDGET_FINAL_DONE", flush=True)
