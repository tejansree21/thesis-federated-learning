"""Tests for the regression adapter (fedplug/adapters/mlp_reg.py)."""
import numpy as np
import pytest

from fedplug.adapters.mlp import init_mlp
from fedplug.adapters.mlp_reg import MLPRegClient, _grads, _score
from fedplug.simulate import simulate
from fedplug.strategies import ALL, AgentPolicy, FedAvg, FedPer, FedProx, Scaffold
from fedplug.types import FitConfig


def _sites(n_sites=4, d=6, seed=0):
    """Sites share a linear signal but each has its own intercept (the 'hospital-specific adjustment')."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=d)
    out = []
    for s in range(n_sites):
        X = rng.normal(size=(120 + 30 * s, d))
        y = X @ w + 0.8 * (s - n_sites / 2) + 0.05 * rng.normal(size=len(X))
        out.append(MLPRegClient(f"s{s}", X[:100 + 30 * s], y[:100 + 30 * s], X[100 + 30 * s:], y[100 + 30 * s:], batch=16))
    return out


def test_gradient_matches_finite_difference():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(10, 4)), rng.normal(size=10)
    p = init_mlp(4, 5, 1, seed=2)
    g = _grads(p, X, y)
    for i in range(4):
        flat = p[i].reshape(-1)
        for j in rng.choice(flat.size, size=min(3, flat.size), replace=False):
            q = [a.copy() for a in p]
            q[i].reshape(-1)[j] += 1e-6
            lo = [a.copy() for a in p]
            lo[i].reshape(-1)[j] -= 1e-6
            fd = (_score(q, X, y)[0] - _score(lo, X, y)[0]) / 2e-6
            assert abs(fd - g[i].reshape(-1)[j]) < 1e-5


def test_fedprox_mu0_equals_fedavg_and_runs_are_repeatable():
    init = init_mlp(6, 8, 1, seed=0)
    a = simulate(FedAvg(), _sites(), init, rounds=4, epochs=1, lr=0.02)
    b = simulate(FedProx(mu=0.0), _sites(), init, rounds=4, epochs=1, lr=0.02)
    for x, y in zip(a["weights"], b["weights"]):
        assert np.allclose(x, y)
    clients = _sites()
    c1 = simulate(FedAvg(), clients, init, rounds=3, epochs=1, lr=0.02)
    c2 = simulate(FedAvg(), clients, init, rounds=3, epochs=1, lr=0.02)
    for x, y in zip(c1["weights"], c2["weights"]):
        assert np.array_equal(x, y)


def test_federated_training_reduces_error():
    clients = _sites()
    init = init_mlp(6, 16, 1, seed=0)
    before = np.mean([c.evaluate(init)[0] for c in clients])
    out = simulate(FedAvg(), clients, init, rounds=15, epochs=2, lr=0.02)
    after = np.mean([c.evaluate(out["weights"])[0] for c in clients])
    assert after < 0.5 * before and not out["diverged"]


def test_fedper_keeps_head_local_and_personalisation_helps_with_site_offsets():
    clients = _sites()
    init = init_mlp(6, 16, 1, seed=0)
    out = simulate(FedPer(), clients, init, rounds=15, epochs=2, lr=0.02)
    shared = np.mean([c.evaluate(out["weights"])[0] for c in clients])
    own = np.mean([c.evaluate(out["weights"], personalised=True)[0] for c in clients])
    assert own < shared          # own head absorbs the site-specific intercept
    heads = [c._head[3].copy() for c in clients]
    assert not np.allclose(heads[0], heads[1])     # heads differ per site and were never averaged


def test_scaffold_and_agent_run_on_regression():
    init = init_mlp(6, 8, 1, seed=0)
    out = simulate(Scaffold(), _sites(), init, rounds=3, epochs=1, lr=0.02)
    assert not out["diverged"]
    groups = {f"s{i}": ("a" if i < 2 else "b") for i in range(4)}
    out = simulate(AgentPolicy(groups), _sites(), init, rounds=3, epochs=1, lr=0.02)
    assert not out["diverged"]


def test_confound_probe_is_refused_for_regression():
    c = _sites()[0]
    with pytest.raises(AssertionError, match="classification-only"):
        c.fit(init_mlp(6, 4, 1), FitConfig(probe="legacy"))


def test_predict_matches_evaluate():
    c = _sites()[0]
    p = init_mlp(6, 8, 1, seed=3)
    mse = float(np.mean((c.predict(p, c.Xva) - c.yva) ** 2))
    assert abs(mse - c.evaluate(p)[0]) < 1e-12
