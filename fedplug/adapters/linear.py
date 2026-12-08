"""Linear-model adapters (numpy): softmax regression for classification and least squares for regression, as FedClients.

Weights = [W (d, k), b (k,)]. They are Tier 2 capable (the training loop is ours, so FedProx and SCAFFOLD apply) and
Tier 1 as usual, except FedPer: a linear model has no backbone/head split, so FedPer is not offered for it.
"""
import numpy as np

from .mlp import MLPClient
from .mlp_reg import MLPRegClient  # noqa: F401  (re-exported for symmetry)


def init_linear(d, k, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, np.sqrt(1 / d), (d, k)), np.zeros(k)]


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _clf_score(p, X, y):
    pr = _softmax(X @ p[0] + p[1])
    return float(-np.log(np.clip(pr[np.arange(len(y)), y], 1e-12, None)).mean()), float((pr.argmax(1) == y).mean())


def _clf_grads(p, X, y):
    d = _softmax(X @ p[0] + p[1])
    d[np.arange(len(y)), y] -= 1
    d /= len(y)
    return [X.T @ d, d.sum(0)]


def _reg_score(p, X, y):
    mse = float(np.mean(((X @ p[0] + p[1])[:, 0] - y) ** 2))
    var = float(np.var(y))
    return mse, (1.0 - mse / var) if var > 1e-12 else 0.0


def _reg_grads(p, X, y):
    d = (2.0 * ((X @ p[0] + p[1])[:, 0] - y) / len(y))[:, None]
    return [X.T @ d, d.sum(0)]


class LinearClfClient(MLPClient):
    _grads_fn = staticmethod(_clf_grads)
    _score_fn = staticmethod(_clf_score)
    _predict_fn = staticmethod(lambda p, X: _softmax(X @ p[0] + p[1]))


class LinearRegClient(MLPClient):
    _grads_fn = staticmethod(_reg_grads)
    _score_fn = staticmethod(_reg_score)
    _predict_fn = staticmethod(lambda p, X: (X @ p[0] + p[1])[:, 0])
    _ydtype = float

    def fit(self, weights, cfg):
        assert not cfg.probe, "the confound probe is a classification-only mechanism; it is not defined for a continuous target"
        return super().fit(weights, cfg)
