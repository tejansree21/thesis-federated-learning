"""Linear adapters and the generic tensor count in MLPClient.fit."""
import numpy as np

from fedplug.adapters.linear import LinearClfClient, LinearRegClient, _clf_grads, _clf_score, _reg_grads, _reg_score, init_linear
from fedplug.adapters.mlp import MLPClient, init_mlp
from fedplug.simulate import simulate
from fedplug.strategies import AgentPolicy, FedAvg, FedProx, Scaffold


def _fd(score, grads, p, X, y):
    g = grads(p, X, y)
    for i in range(len(p)):
        flat = p[i].reshape(-1)
        for j in range(min(4, flat.size)):
            hi = [a.copy() for a in p]; hi[i].reshape(-1)[j] += 1e-6
            lo = [a.copy() for a in p]; lo[i].reshape(-1)[j] -= 1e-6
            assert abs((score(hi, X, y)[0] - score(lo, X, y)[0]) / 2e-6 - g[i].reshape(-1)[j]) < 1e-5


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 5))
    _fd(_clf_score, _clf_grads, init_linear(5, 3, 1), X, rng.integers(0, 3, 12))
    _fd(_reg_score, _reg_grads, init_linear(5, 1, 1), X, rng.normal(size=12))


def _sites(kind):
    rng = np.random.default_rng(2)
    out = []
    for s in range(4):
        X = rng.normal(size=(150, 4))
        if kind == "clf":
            y = (X[:, 0] + 0.5 * X[:, 1] + 0.3 * rng.normal(size=150) > 0).astype(int)
            out.append(LinearClfClient(f"s{s}", X[:120], y[:120], X[120:], y[120:], batch=16))
        else:
            y = X @ np.array([1.0, -0.5, 0.2, 0.0]) + 0.1 * rng.normal(size=150)
            out.append(LinearRegClient(f"s{s}", X[:120], y[:120], X[120:], y[120:], batch=16))
    return out


def test_linear_models_train_with_every_applicable_mechanism():
    for kind, k in (("clf", 2), ("reg", 1)):
        init = init_linear(4, k, 0)
        for strat in (FedAvg(), FedProx(0.01), Scaffold(), AgentPolicy({f"s{i}": "g" for i in range(4)})):
            clients = _sites(kind)
            before = np.mean([c.evaluate(init)[0] for c in clients])
            out = simulate(strat, clients, init, rounds=20, epochs=2, lr=0.1)
            after = np.mean([c.evaluate(out["weights"])[0] for c in clients])
            assert not out["diverged"] and after < before, (kind, strat.name)


def test_predict_shapes_and_classification_probabilities_sum_to_one():
    c = _sites("clf")[0]
    pr = c.predict(init_linear(4, 2), c.Xva)
    assert pr.shape == (len(c.yva), 2) and np.allclose(pr.sum(1), 1)
    m = MLPClient("m", c.Xtr, c.ytr, c.Xva, c.yva)
    assert m.predict(init_mlp(4, 8, 2), c.Xva).shape == (len(c.yva), 2)
    assert _sites("reg")[0].predict(init_linear(4, 1), c.Xva).shape == (len(c.yva),)
