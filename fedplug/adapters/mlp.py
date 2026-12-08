"""Reference adapter: a numpy one-hidden-layer MLP client for tabular data (also loads per-site CSV files).

This is the template for other adapters. A torch or scikit-learn adapter implements the same FedClient methods; the
only non-trivial part is applying cfg.mu / cfg.c_global inside the local training loop (Tier 2 mechanisms).
Weights = [W1 (d,h), b1 (h,), W2 (h,k), b2 (k,)]; FedPer's head is tensors 2 and 3.
"""
from pathlib import Path

import numpy as np

from ..client import FedClient
from ..confound import dampening
from ..core import stable_seed
from ..types import FitResult


def init_mlp(d, hidden, k, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, np.sqrt(2 / d), (d, hidden)), np.zeros(hidden),
            rng.normal(0, np.sqrt(2 / hidden), (hidden, k)), np.zeros(k)]


def _forward(p, X):
    h = np.maximum(X @ p[0] + p[1], 0)
    z = h @ p[2] + p[3]
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return h, e / e.sum(1, keepdims=True)


def _score(p, X, y):
    _, pr = _forward(p, X)
    loss = float(-np.log(np.clip(pr[np.arange(len(y)), y], 1e-12, None)).mean())
    return loss, float((pr.argmax(1) == y).mean())


def _grads(p, X, y):
    h, pr = _forward(p, X)
    d = pr.copy()
    d[np.arange(len(y)), y] -= 1
    d /= len(y)
    dh = (d @ p[2].T) * (h > 0)
    return [X.T @ dh, dh.sum(0), h.T @ d, d.sum(0)]


class MLPClient(FedClient):
    # Hooks a subclass can swap (see mlp_reg.MLPRegClient): the loss/gradient/score functions and the label dtype.
    _grads_fn = staticmethod(_grads)
    _score_fn = staticmethod(_score)
    _ydtype = int
    _predict_fn = staticmethod(lambda p, X: _forward(p, X)[1])      # class probabilities for the classifier

    def __init__(self, cid, Xtr, ytr, Xva=None, yva=None, nuis=None, batch=32):
        self.id = cid
        self.Xtr, self.ytr = np.asarray(Xtr, float), np.asarray(ytr, self._ydtype)
        self.Xva = self.Xtr if Xva is None else np.asarray(Xva, float)
        self.yva = self.ytr if yva is None else np.asarray(yva, self._ydtype)
        self.nuis = None if nuis is None else np.asarray(nuis, float)
        self.batch = batch
        self.reset()

    @property
    def n_examples(self):
        return len(self.ytr)

    def reset(self):
        self._head = None      # FedPer: own head tensors, never uploaded
        self._c = None         # SCAFFOLD: own control variate
        self._probe = {}

    def _overlay(self, weights, local_idx):
        p = [None if w is None else np.array(w, float) for w in weights]
        if self._head is not None:
            for i in local_idx:
                p[i] = self._head[i].copy()
        return p

    def fit(self, weights, cfg):
        p = self._overlay(weights, cfg.local_idx)
        start = [a.copy() for a in p]
        cg = cfg.c_global
        if cg is not None and self._c is None:
            self._c = [np.zeros_like(a) for a in p]
        parts = ("train", self.id, cfg.round) + ((cfg.seed,) if cfg.seed else ())
        rng = np.random.default_rng(stable_seed(*parts))
        n, steps, losses = len(self.ytr), 0, []
        for _ in range(cfg.epochs):
            order = rng.permutation(n)
            for s in range(0, n, self.batch):
                idx = order[s:s + self.batch]
                g = self._grads_fn(p, self.Xtr[idx], self.ytr[idx])
                for i in range(len(p)):
                    if cfg.mu > 0:
                        g[i] = g[i] + cfg.mu * (p[i] - start[i])
                    if cg is not None:
                        g[i] = g[i] - self._c[i] + cg[i]
                    p[i] = p[i] - cfg.lr * g[i]
                steps += 1
            losses.append(self._score_fn(p, self.Xtr, self.ytr)[0])
        res = FitResult(self.id, [None if i in cfg.local_idx else p[i] for i in range(len(p))], n,
                        metrics=dict(train_loss=float(np.mean(losses)), val_acc=self._score_fn(p, self.Xva, self.yva)[1], steps=steps))
        if cfg.local_idx:
            self._head = {i: p[i].copy() for i in cfg.local_idx}
        if cfg.probe:
            assert self.nuis is not None, f"client {self.id} has no nuisance features, so it cannot run the confound probe"
            if cfg.probe not in self._probe:
                self._probe[cfg.probe] = dampening(self.nuis, self.ytr, mode=cfg.probe, seed=stable_seed("probe", self.id))
            res.extras["dampening"], res.extras["score"] = self._probe[cfg.probe]
        if cg is not None:      # option II control-variate update
            c_new = [self._c[i] - cg[i] + (start[i] - p[i]) / (max(steps, 1) * cfg.lr) for i in range(len(p))]
            res.extras["c_delta"] = [c_new[i] - self._c[i] for i in range(len(p))]
            self._c = c_new
        return res

    def predict(self, weights, X, personalised=False):
        """Class probabilities (classifier) or values (regression) with the shared weights, or this client's own kept tensors (FedPer)."""
        p = self._overlay(weights, tuple(self._head or ())) if personalised else [np.asarray(w, float) for w in weights]
        return self._predict_fn(p, np.asarray(X, float))

    def evaluate(self, weights, data=None, personalised=False):
        p = self._overlay(weights, tuple(self._head or ())) if personalised else [np.asarray(w, float) for w in weights]
        X, y = (self.Xva, self.yva) if data is None else (np.asarray(data[0], float), np.asarray(data[1], self._ydtype))
        return self._score_fn(p, X, y)


def apply_scaler(X, scaler):
    """(X - mean) / std with constant columns (std ~ 0) left unscaled instead of divided by ~0, which turns a single
    non-zero value at another site into an enormous feature and makes training overflow."""
    mean, std = np.asarray(scaler[0], float), np.asarray(scaler[1], float)
    return (np.asarray(X, float) - mean) / np.where(std > 1e-8, std, 1.0)


def clients_from_csvs(paths, label_col, classes, nuisance_cols=(), scaler=None, val_frac=0.15, seed=0, batch=32):
    """One MLPClient per CSV file, each file = one site's local data (it is read here, inside the site's own process).
    classes : the agreed label vocabulary (a protocol-level fact, not data); labels become indices into it.
    scaler  : (mean, std) arrays for the feature columns, agreed across sites (e.g. from a public reference sample).
              None = no scaling. Feature preprocessing MUST be identical at every site, or the averaged weights are
              meaningless; this is a requirement of federated averaging, not of this library.
    Columns other than the label and `nuisance_cols` are the features."""
    import pandas as pd
    index = {c: i for i, c in enumerate(classes)}
    clients = []
    for path in paths:
        df = pd.read_csv(path)
        feats = [c for c in df.columns if c != label_col and c not in nuisance_cols]
        X = df[feats].to_numpy(float)
        if scaler is not None:
            X = apply_scaler(X, scaler)
        y = df[label_col].map(index)
        assert y.notna().all(), f"{path}: labels outside the agreed classes {list(classes)}"
        y = y.to_numpy(int)
        nuis = df[list(nuisance_cols)].to_numpy(float) if nuisance_cols else None
        order = np.random.default_rng(stable_seed("split", Path(path).name, seed)).permutation(len(y))
        n_va = int(round(val_frac * len(y)))
        va, tr = order[:n_va], order[n_va:]
        clients.append(MLPClient(Path(path).stem, X[tr], y[tr], X[va] if n_va else None,
                                 y[va] if n_va else None, None if nuis is None else nuis[tr], batch=batch))
    return clients
