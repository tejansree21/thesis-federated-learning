"""Regression variant of the reference numpy MLP adapter (one hidden ReLU layer, linear output, mean squared error).

Same FedClient contract and the same four tensors [W1, b1, W2, b2] as the classification adapter, so all the Strategy objects
(FedAvg, FedProx, Adaptive, AgentPolicy, FedPer, SCAFFOLD) run on it unchanged: FedPer's head is again tensors 2 and 3.

What differs, and how a mechanism sees it:
  * the model's score is R^2 (not accuracy). `evaluate` returns (mse, r2) and a fit's `metrics["val_acc"]` carries the local
    validation R^2, which is the field the Adaptive strategy weights by (it clips at 0.05, so a negative R^2 gets the floor).
  * ConfoundAware is NOT supported: its probe asks whether nuisance features predict a class label, which is undefined for a
    continuous target. MLPRegClient therefore refuses a probe request instead of silently returning nonsense.
Labels are assumed already standardised by a target scaler agreed across sites (a protocol-level constant, like the feature scaler).
"""
import numpy as np

from .mlp import MLPClient, init_mlp  # noqa: F401  (init_mlp re-exported for callers: use k=1)


def _forward(p, X):
    h = np.maximum(X @ p[0] + p[1], 0)
    return h, (h @ p[2] + p[3])[:, 0]


def _score(p, X, y):
    _, pred = _forward(p, X)
    mse = float(np.mean((pred - y) ** 2))
    var = float(np.var(y))
    return mse, (1.0 - mse / var) if var > 1e-12 else 0.0


def _grads(p, X, y):
    h, pred = _forward(p, X)
    d = (2.0 * (pred - y) / len(y))[:, None]
    dh = (d @ p[2].T) * (h > 0)
    return [X.T @ dh, dh.sum(0), h.T @ d, d.sum(0)]


class MLPRegClient(MLPClient):
    _grads_fn = staticmethod(_grads)
    _score_fn = staticmethod(_score)
    _ydtype = float

    def fit(self, weights, cfg):
        assert not cfg.probe, "the confound probe is a classification-only mechanism; it is not defined for a continuous target"
        return super().fit(weights, cfg)

    def predict(self, weights, X, personalised=False):
        """Predictions (standardised units) with the shared weights, or with this client's own kept tensors (FedPer)."""
        p = self._overlay(weights, tuple(self._head or ())) if personalised else [np.asarray(w, float) for w in weights]
        return _forward(p, np.asarray(X, float))[1]
