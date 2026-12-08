"""One workbench job: load the session's files, prepare, tune (optional), train every method on every seed in parallel, compare, write results.json.

Runs in its own process (started by the server), reports progress through progress.json, and is resumable only at job granularity.
"""
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from . import data as D
from . import runner as R
from .stats import compare
from .verdict import build

DEFAULTS = dict(model="mlp", hidden=64, batch=64, rounds=30, epochs=2, mu=0.01, lr=0.05, seeds=3, tune=True, mechanisms=None)
G = {}                                                     # per-process cache for pool workers


# ------------------------------------------------------------------ prepared-data persistence (npz, no pickle)
def save_prepared(prep, path):
    arrays, meta = {}, dict(task=prep.task, classes=prep.classes, feature_names=prep.feature_names, cat_names=prep.cat_names, sites=prep.sites,
                            target_mean=prep.target_mean, target_std=prep.target_std, n_classes=prep.n_classes, notes=prep.notes, cat_levels=prep.cat_levels, present={})
    for i, s in enumerate(prep.sites):
        for split, part in prep.parts[s].items():
            if part is None:
                continue
            meta["present"][f"{i}|{split}"] = part["nuis"] is not None
            for k in ("X", "y", "cat") + (("nuis",) if part["nuis"] is not None else ()):
                arrays[f"{i}|{split}|{k}"] = part[k]
    np.savez(path, **arrays)
    json.dump(meta, open(path + ".json", "w"))


def load_prepared(path):
    meta = json.load(open(path + ".json"))
    z = np.load(path, allow_pickle=False)
    parts = {}
    for i, s in enumerate(meta["sites"]):
        parts[s] = {}
        for split in ("train", "val", "test", "unseen"):
            key = f"{i}|{split}"
            if key in meta["present"]:
                parts[s][split] = dict(X=z[f"{key}|X"], y=z[f"{key}|y"], cat=z[f"{key}|cat"], nuis=z[f"{key}|nuis"] if meta["present"][key] else None)
            else:
                parts[s][split] = None
    return D.Prepared(task=meta["task"], classes=meta["classes"], feature_names=meta["feature_names"], cat_names=meta["cat_names"], sites=meta["sites"],
                      parts=parts, target_mean=meta["target_mean"], target_std=meta["target_std"], n_classes=meta["n_classes"], notes=meta["notes"], cat_levels=meta.get("cat_levels", []))


def load_uploaded_weights(path):
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as z:
        names = sorted(z.files, key=lambda n: int("".join(ch for ch in n if ch.isdigit()) or 0))
        return [np.asarray(z[n], float) for n in names]


def _init_worker(job_dir):
    cfg = json.load(open(os.path.join(job_dir, "run_config.json")))
    G["prep"] = load_prepared(os.path.join(job_dir, "prepared.npz"))
    G["cfg"] = cfg
    G["uploaded"] = load_uploaded_weights(os.path.join(job_dir, "..", "weights.npz"))


def _task(args):
    kind = args[0]
    prep, cfg, up = G["prep"], G["cfg"], G["uploaded"]
    if kind == "tune":
        _, method, lr = args
        init = R.init_weights(prep, cfg, 0, up)
        val = {}
        if method == "centralised":
            c, w = R.train_pooled(prep, cfg, lr, cfg["rounds"] * cfg["epochs"], 0, init)
            from fedplug.core import all_finite
            val["epochs"] = R.val_macro(prep, lambda s, X: c.predict(w, X)) if all_finite(w) else None
        else:
            pers = method == "fedper"
            rounds = [m * cfg["rounds"] for m in R.ROUND_MULT]

            def cb(r, w, clients):
                val[str(r)] = R.val_macro(prep, R.global_predict(clients, w, personalised=pers))
            R.fed_train(prep, cfg, method, lr, max(rounds), 0, init, set(rounds), cb)
            for r in rounds:
                val.setdefault(str(r), None)
        return ("tune", method, lr, val)
    _, method, seed, lr, rounds = args
    out, rows = R.run_method(prep, cfg, method, seed, lr, rounds, up)
    return ("final", method, seed, out, rows)


def _workers(prep, cfg):
    n = sum(len(prep.parts[s]["train"]["y"]) for s in prep.sites if prep.parts[s]["train"] is not None)
    per_worker = max(n * prep.d * 8 * 3, 1)                       # float64 copies in each worker, with headroom
    return int(max(1, min((os.cpu_count() or 4) - 2, 6, 6e9 // per_worker)))


def estimate(prep, cfg):
    rt = R.estimate_round_seconds(prep, cfg, rounds=2)
    mech = cfg["mechanisms"]
    fams = {R.FAMILY[m] for m in mech}
    w = _workers(prep, cfg)
    R_ = cfg["rounds"]
    quick = rt * R_ * (len(mech) + 2) * cfg["seeds"] / (w * 0.7)
    tune_units = len(fams) * len(R.LR_GRID) * max(R.ROUND_MULT) * R_ + len(R.LR_GRID) * R_
    final_units = (len(mech) * 3 + 2) * R_ * cfg["seeds"]
    fair = rt * (tune_units + final_units) / (w * 0.7)
    return dict(round_seconds=rt, quick_seconds=float(quick), fair_seconds=float(fair), workers=w)


def _progress(job_dir, **kw):
    p = os.path.join(job_dir, "progress.json")
    cur = json.load(open(p)) if os.path.exists(p) else {}
    cur.update(kw, updated=time.time())
    json.dump(cur, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)


def _aggregate_runs(prep, runs, which):
    """runs: {seed: dict(results, rows)} -> summary over seeds for one test set."""
    seeds = [s for s in runs if which in runs[s]["results"]]
    if not seeds:
        return None
    macro = np.array([runs[s]["results"][which]["macro"] for s in seeds])
    pooled = np.array([runs[s]["results"][which]["pooled"] for s in seeds])
    worst = np.array([runs[s]["results"][which]["worst"] for s in seeds])
    sites = sorted(set.union(*[set(runs[s]["results"][which]["per_site"]) for s in seeds]))
    per_site = {st: dict(n=runs[seeds[0]]["results"][which]["per_site"][st]["n"],
                         primary=float(np.mean([runs[s]["results"][which]["per_site"][st]["primary"] for s in seeds]))) for st in sites}
    sec = {k: float(np.mean([runs[s]["results"][which]["secondary"][k] for s in seeds if runs[s]["results"][which]["secondary"][k] is not None]))
           for k in runs[seeds[0]]["results"][which]["secondary"]}
    return dict(macro_mean=float(macro.mean()), macro_sd=float(macro.std(ddof=1)) if len(macro) > 1 else 0.0, pooled_mean=float(pooled.mean()),
                worst_mean=float(worst.mean()), worst_site=runs[seeds[0]]["results"][which]["worst_site"], per_site=per_site, secondary=sec,
                per_seed_macro=[float(x) for x in macro], n_sites_macro=runs[seeds[0]]["results"][which]["n_sites_macro"])


def run_job(session_dir):
    job_dir = os.path.join(session_dir, "job")
    os.makedirs(job_dir, exist_ok=True)
    t_start = time.time()
    try:
        cfg_in = json.load(open(os.path.join(session_dir, "config.json")))
        cfg = {**DEFAULTS, **{k: v for k, v in cfg_in.items() if k != "spec"}}
        spec = D.Spec.from_dict(cfg_in["spec"])
        files = sorted(f for f in os.listdir(os.path.join(session_dir, "files")))
        tables = D.load_tables([(f, open(os.path.join(session_dir, "files", f), "rb").read()) for f in files], site_col=spec.site_col)
        prep = D.prepare(tables, spec)
        cfg["mechanisms"] = [m for m in (cfg["mechanisms"] or R.available(cfg["model"], prep.task, bool(spec.nuis_cols))) if m in R.available(cfg["model"], prep.task, bool(spec.nuis_cols))]
        up = load_uploaded_weights(os.path.join(session_dir, "weights.npz"))
        if up is not None:
            ok, msg = R.check_weights(up, prep, cfg)
            if not ok:
                raise ValueError(msg)
            cfg["hidden"] = int(up[0].shape[1]) if cfg["model"] == "mlp" else cfg["hidden"]
        save_prepared(prep, os.path.join(job_dir, "prepared.npz"))
        json.dump(cfg, open(os.path.join(job_dir, "run_config.json"), "w"))
        _progress(job_dir, status="running", phase="baselines", done=0, total=1, message="Fitting the simple baselines", started=t_start)

        # ---- baselines (deterministic; same rows for every seed): trivial, and the best single-column lookup. 'The bar' is the better on validation.
        preds, bar, val_scores = R.baseline_predictors(prep)
        methods, runs = {}, {}
        which_sets = ["test"] + (["unseen"] if any(prep.parts[s]["unseen"] is not None and len(prep.parts[s]["unseen"]["y"]) for s in prep.sites) else [])
        seeds = list(range(int(cfg["seeds"])))
        lookups = [n for n in preds if n.startswith("lookup")]
        chosen_names = {"trivial": next(n for n in preds if n.startswith("trivial"))}
        if lookups:
            chosen_names["lookup"] = min(lookups, key=val_scores.get)
        for key, name in chosen_names.items():
            res, rows = {}, {}
            for wh in which_sets:
                per, rl = R.eval_part_predictor(prep, preds[name], wh)
                res[wh], rows[wh] = R.summarise(prep, per), rl
            runs[key] = {s: dict(results=res, rows=rows) for s in seeds}
            methods[key] = dict(label=name, kind="baseline", status="ok", val=float(val_scores[name]))
        bar_key = min(chosen_names, key=lambda k: val_scores[chosen_names[k]])

        # ---- tuning
        mech = cfg["mechanisms"]
        learned = mech + ["centralised", "local"]
        chosen = {}
        workers = _workers(prep, cfg)
        if cfg["tune"]:
            fams = sorted({R.FAMILY[m] for m in mech})
            reps = {"fedavg": "fedavg", "fedper": "fedper", "scaffold": "scaffold"}
            tasks = [("tune", reps[f], lr) for f in fams for lr in R.LR_GRID] + [("tune", "centralised", lr) for lr in R.LR_GRID]
            _progress(job_dir, phase="tuning", done=0, total=len(tasks), message="Tuning learning rate and rounds on validation rows")
            tune = {}
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(job_dir,)) as ex:
                futs = [ex.submit(_task, t) for t in tasks]
                for i, fu in enumerate(as_completed(futs), 1):
                    _, method, lr, val = fu.result()
                    tune[(method, lr)] = val
                    _progress(job_dir, done=i, message=f"Tuned {i} of {len(tasks)} settings")
            for method in {t[1] for t in tasks}:
                cands = [(v, lr, k) for (m, lr), val in tune.items() if m == method for k, v in val.items() if v is not None and np.isfinite(v)]
                if not cands:
                    chosen[method] = None
                    continue
                v, lr, k = min(cands, key=lambda c: (c[0], int(c[2]) if c[2].isdigit() else 0))
                chosen[method] = dict(lr=lr, rounds=(cfg["rounds"] if k == "epochs" else int(k)), val=float(v))
            cfg["tuning"] = {f"{m}": c for m, c in chosen.items()}
        # ---- final runs
        def setting(m):
            if not cfg["tune"]:
                return cfg["lr"], cfg["rounds"]
            c = chosen.get({"centralised": "centralised", "local": "centralised"}.get(m, R.FAMILY.get(m)))
            return (c["lr"], c["rounds"]) if c else (cfg["lr"], cfg["rounds"])
        tasks = [("final", m, s, *setting(m)) for m in learned for s in seeds]
        _progress(job_dir, phase="final", done=0, total=len(tasks), message="Training every method on every seed")
        fruns = {m: {} for m in learned}
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(job_dir,)) as ex:
            futs = [ex.submit(_task, t) for t in tasks]
            for i, fu in enumerate(as_completed(futs), 1):
                _, method, seed, out, rows = fu.result()
                fruns[method][seed] = dict(out=out, rows=rows)
                _progress(job_dir, done=i, message=f"Finished {i} of {len(tasks)} runs")
        for m in learned:
            ok = {s: dict(results=v["out"]["results"], rows=v["rows"]) for s, v in fruns[m].items() if v["out"].get("status") == "ok"}
            if len(ok) < len(seeds):
                st = "diverged (non-finite weights)" if not ok else f"diverged in {len(seeds) - len(ok)} of {len(seeds)} seeds"
                methods[m] = dict(label=R.MECHANISMS.get(m, {"centralised": "Centralised (pooled data)", "local": "Local-only (each site alone)"}.get(m, m)), kind="learned", status=st)
                if not ok:
                    continue
            else:
                methods[m] = dict(label=R.MECHANISMS.get(m, {"centralised": "Centralised (pooled data)", "local": "Local-only (each site alone)"}.get(m, m)),
                                  kind="mechanism" if m in R.MECHANISMS else "reference", status="ok")
            lr, rounds = setting(m)
            methods[m]["setting"] = dict(lr=lr, rounds=rounds if m in R.MECHANISMS else cfg["rounds"] * cfg["epochs"], tuned=bool(cfg["tune"]))
            runs[m] = ok
        # ---- aggregate and compare
        _progress(job_dir, phase="analysis", message="Comparing methods")
        for m in list(methods):
            r = runs.get(m, {})
            for wh in which_sets:
                a = _aggregate_runs(prep, r, wh) if r else None
                if a:
                    methods[m][wh] = a
        comps = {}
        pairs = [(m, bar_key) for m in mech + ["centralised"] if m in runs] + [(m, "fedavg") for m in mech if m != "fedavg" and "fedavg" in runs and m in runs] + \
                [(m, "local") for m in mech if m in runs and "local" in runs] + [("fedavg", "centralised")] + [(bar_key, "local")]
        for a, b in pairs:
            if a in runs and b in runs:
                for wh in which_sets:
                    c = compare(runs[a], runs[b], prep.task, wh)
                    if c:
                        comps[f"{a}|{b}|{wh}"] = c
        excluded = sorted({s for s in prep.sites if prep.parts[s]["test"] is None or len(prep.parts[s]["test"]["y"]) < D.MIN_TEST_ROWS_MACRO})
        meta = dict(task=prep.task, model=cfg["model"], hidden=cfg["hidden"], n_sites=len(prep.sites), n_features=prep.d, n_seeds=len(seeds), tuned=bool(cfg["tune"]),
                    mechanisms=mech, bar=bar_key, target=spec.target, classes=prep.classes, which_sets=which_sets, excluded_sites=excluded,
                    config={k: cfg[k] for k in ("rounds", "epochs", "mu", "batch", "lr", "seeds", "hidden")}, tuning=cfg.get("tuning"), uploaded_weights=up is not None,
                    seconds=time.time() - t_start, notes=prep.notes, feature_names=prep.feature_names[:200],
                    seed_scope="Seeds vary the initial weights and the batch order, not the train/validation/test split, so the intervals do not include split-to-split variation.",
                    unit="error rate" if prep.task == "classification" else f"RMSE in {spec.target} units", split_seed=spec.split_seed,
                    primary_metric="macro" if len([s for s in prep.sites if prep.parts[s]["test"] is not None and len(prep.parts[s]["test"]["y"]) >= D.MIN_TEST_ROWS_MACRO]) >= 8 else "pooled")
        res = dict(meta=meta, methods=methods, comparisons=comps, profile=D.jsonable(D.profile(tables, spec)))
        res["verdict"] = build(res)
        json.dump(D.jsonable(res), open(os.path.join(session_dir, "results.json"), "w"))
        _progress(job_dir, status="done", phase="done", message="Finished", finished=time.time())
    except Exception as e:  # noqa: BLE001
        _progress(job_dir, status="error", phase="error", message=f"{type(e).__name__}: {str(e)[:400]}", trace=traceback.format_exc()[-1500:])
        raise
