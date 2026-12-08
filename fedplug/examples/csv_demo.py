"""
Drop-in test: the thesis's federated mechanisms on tabular CSV data, with no change to any mechanism.

Data: scikit-learn's bundled `digits` table (1797 rows, 64 numeric columns, 10 classes), chosen only because it ships with
scikit-learn and needs no download. It is NOT a business or clinical dataset, so this tests the plumbing and the
behaviour on a non-IID split, not any real-world claim.

What is set up, and what is injected (so nothing here is a hidden advantage):
  * 8 sites, label-skewed with a Dirichlet(alpha=0.3) split, written to one CSV file per site and read back by
    clients_from_csvs(), exactly as a site's own data file would be.
  * ONE injected nuisance column, `batch_effect`, that tracks the label at site 2 only (a stand-in for the thesis's
    confounded scanner). It is not in the features. Without it the confound-aware rule has nothing to act on.
  * Feature scaling uses (mean, std) from a 10% public reference sample, agreed by all sites in advance.

Run:  python -m fedplug.examples.csv_demo        (about a minute; writes csv_demo_results.json next to this file)
"""
import json
import os
import tempfile

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

from fedplug import ALL, FedAvg, simulate
from fedplug.adapters import MLPClient, apply_scaler, clients_from_csvs, init_mlp

N_SITES, ROUNDS, EPOCHS, LR, HIDDEN, SEEDS = 8, 20, 2, 0.05, 32, (1, 2, 3)
HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = list(range(10))


def make_sites(seed, tmp):
    X, y = load_digits(return_X_y=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    te, ref, pool = order[:360], order[360:540], order[540:]          # test set, public reference sample, site pool
    Xp, yp = X[pool], y[pool]
    while True:                                                       # Dirichlet label skew; no tiny sites
        site = np.empty(len(yp), int)
        for c in CLASSES:
            idx = np.where(yp == c)[0]
            rng.shuffle(idx)
            share = rng.dirichlet(0.3 * np.ones(N_SITES))
            cuts = (np.cumsum(share) * len(idx)).astype(int)[:-1]
            for s, part in enumerate(np.split(idx, cuts)):
                site[part] = s
        if np.bincount(site, minlength=N_SITES).min() >= 40:
            break
    paths = []
    for s in range(N_SITES):
        m = site == s
        df = pd.DataFrame(Xp[m], columns=[f"px{i}" for i in range(64)])
        df["digit"] = yp[m]
        df["batch_effect"] = rng.normal(0, 0.15, m.sum()) + (0.5 * (yp[m] - 4.5) if s == 2 else 0.0)
        p = os.path.join(tmp, f"site_{s}.csv")
        df.to_csv(p, index=False)
        paths.append(p)
    scaler = (X[ref].mean(0), X[ref].std(0))
    Xt = apply_scaler(X[te], scaler)
    return paths, scaler, (Xt, y[te])


def run_all(seed):
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        paths, scaler, test = make_sites(seed, tmp)
        clients = clients_from_csvs(paths, "digit", CLASSES, nuisance_cols=["batch_effect"], scaler=scaler, seed=seed)
        w0 = init_mlp(64, HIDDEN, 10, seed=seed)
        groups = {c.id: ("A" if i % 2 == 0 else "B") for i, c in enumerate(clients)}
        run = dict(rounds=ROUNDS, epochs=EPOCHS, lr=LR, test=test, seed=seed + 1)

        pooled = MLPClient("pooled", np.vstack([c.Xtr for c in clients]), np.concatenate([c.ytr for c in clients]))
        out["centralized (upper bound)"] = simulate(FedAvg(), [pooled], w0, **run)["final_acc"]
        out["local only (mean of sites)"] = float(np.mean([simulate(FedAvg(), [c], w0, **run)["final_acc"] for c in clients]))
        entries = [("fedavg", ALL["fedavg"]()), ("fedprox", ALL["fedprox"]()), ("adaptive", ALL["adaptive"]()),
                   ("confound (thesis rule)", ALL["confound"](mode="legacy")),
                   ("confound (chance-corrected, experimental)", ALL["confound"](mode="chance_corrected")),
                   ("agent policy", ALL["agent"](groups)), ("fedper (personalised)", ALL["fedper"]()),
                   ("scaffold", ALL["scaffold"]())]
        for name, strat in entries:
            r = simulate(strat, clients, w0, **run)
            out[name] = None if r["diverged"] else r["final_acc"]

        # an EXISTING trained model: pooled 10% sample, trained alone, then federated fine-tuning starts from it
        sample = np.random.default_rng(seed).permutation(len(pooled.ytr))[: len(pooled.ytr) // 10]
        existing = MLPClient("existing", pooled.Xtr[sample], pooled.ytr[sample])
        w_exist = simulate(FedAvg(), [existing], w0, rounds=ROUNDS, epochs=EPOCHS, lr=LR, test=test, seed=seed + 1)["weights"]
        out["existing model alone (10% sample)"] = float(existing.evaluate(w_exist, test)[1])
        out["fedavg starting from the existing model"] = simulate(FedAvg(), clients, w_exist, **run)["final_acc"]
    return out


def main():
    per_seed = {s: run_all(s) for s in SEEDS}
    names = list(per_seed[SEEDS[0]])
    summary = {}
    print(f"digits table, {N_SITES} label-skewed CSV sites, {ROUNDS} rounds x {EPOCHS} local epochs, seeds {list(SEEDS)}")
    print(f"{'method':46s} {'test acc %':>16s}")
    for n in names:
        vals = [per_seed[s][n] for s in SEEDS]
        if any(v is None for v in vals):
            print(f"{n:46s} {'diverged (NaN)':>16s}")
            summary[n] = None
            continue
        a = np.array(vals) * 100
        summary[n] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), per_seed=[float(x) for x in a])
        print(f"{n:46s} {a.mean():8.2f} +- {a.std(ddof=1):5.2f}")
    with open(os.path.join(HERE, "csv_demo_results.json"), "w") as f:
        json.dump(dict(setup=dict(sites=N_SITES, rounds=ROUNDS, epochs=EPOCHS, lr=LR, hidden=HIDDEN, seeds=list(SEEDS)),
                       summary=summary), f, indent=1)


if __name__ == "__main__":
    main()
