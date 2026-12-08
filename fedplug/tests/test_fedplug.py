"""Unit tests for fedplug. Run from the project root:  python -m unittest fedplug.tests.test_fedplug -v"""
import importlib.util
import os
import tempfile
import unittest

import numpy as np

from fedplug import (Adaptive, AgentPolicy, ConfoundAware, FedAvg, FedPer, FedProx, Scaffold, FitConfig, simulate)
from fedplug.adapters import MLPClient, clients_from_csvs, init_mlp
from fedplug.confound import dampening
from fedplug.core import weighted_average

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def blobs(seed, n, k=3, d=6, shift=0.0, classes=None):
    rng = np.random.default_rng(seed)
    classes = list(range(k)) if classes is None else classes
    y = rng.choice(classes, size=n)
    centers = np.random.default_rng(99).normal(0, 2.0, (k, d))
    return centers[y] + rng.normal(0, 1.0, (n, d)) + shift, y


def federation(n_sites=4, seed=0, nuis=False):
    clients = []
    for s in range(n_sites):
        classes = [s % 3, (s + 1) % 3] if s % 2 == 0 else [0, 1, 2]
        X, y = blobs(seed * 100 + s, 80 + 20 * s, classes=classes)
        z = None
        if nuis:
            z = np.random.default_rng(s).normal(0, 1, (len(y), 2))
        clients.append(MLPClient(f"site{s}", X[:-15], y[:-15], X[-15:], y[-15:], None if z is None else z[:-15]))
    Xt, yt = blobs(777, 300)
    return clients, (Xt, yt), init_mlp(6, 8, 3, seed=seed)


class TestAggregation(unittest.TestCase):
    def test_weighted_average_matches_hand_computation(self):
        a, b = [np.array([1.0, 2.0])], [np.array([3.0, 6.0])]
        out = weighted_average([(a, 1.0), (b, 3.0)])
        np.testing.assert_allclose(out[0], [2.5, 5.0])

    def test_clients_must_agree_on_uploaded_tensors(self):
        with self.assertRaises(AssertionError):
            weighted_average([([np.ones(2), None], 1.0), ([np.ones(2), np.ones(2)], 1.0)])

    def test_zero_total_weight_is_refused(self):
        with self.assertRaises(AssertionError):
            weighted_average([([np.ones(2)], 0.0)])


class TestMechanismRelations(unittest.TestCase):
    """Identities that must hold if the implementations are right."""

    def run_(self, strat, clients, w0, test, rounds=4):
        return simulate(strat, clients, w0, rounds=rounds, epochs=2, lr=0.05, test=test)

    def test_fedprox_mu_zero_equals_fedavg(self):
        clients, test, w0 = federation()
        a = self.run_(FedAvg(), clients, w0, test)
        b = self.run_(FedProx(mu=0.0), clients, w0, test)
        for x, y in zip(a["weights"], b["weights"]):
            np.testing.assert_array_equal(x, y)

    def test_agent_gain_zero_equals_fixed_weighting_fedprox(self):
        clients, test, w0 = federation()
        groups = {c.id: ("A" if i % 2 else "B") for i, c in enumerate(clients)}
        a = self.run_(FedProx(), clients, w0, test)
        b = self.run_(AgentPolicy(groups, gain=0.0), clients, w0, test)
        for x, y in zip(a["weights"], b["weights"]):
            np.testing.assert_allclose(x, y, atol=1e-12)

    def test_agent_matches_the_thesis_implementation(self):
        spec = importlib.util.spec_from_file_location("thesis_agent", os.path.join(ROOT, "fl", "agent_policy.py"))
        thesis = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(thesis)
        from fedplug.agent import CoordinationAgent
        sizes = {n: 50 + 37 * i for i, n in enumerate(thesis.SOURCE_TYPE)}
        old = thesis.CoordinationAgent(sizes, gain=0.5)
        new = CoordinationAgent(sizes, thesis.SOURCE_TYPE, gain=0.5)
        for r in range(1, 9):
            po, pn = old.plan_round(r), new.plan_round(r)
            self.assertEqual(po.selected, pn.selected)
            for k in po.weights:
                self.assertAlmostEqual(po.weights[k], pn.weights[k], places=12)
            applied = {k: v * (1 + 0.1 * r) for k, v in po.weights.items()}
            old.observe(r, applied)
            new.observe(r, applied)

    def test_scaffold_first_round_equals_fedavg_because_variates_start_at_zero(self):
        clients, test, w0 = federation()
        a = self.run_(FedAvg(), clients, w0, test, rounds=1)
        b = self.run_(Scaffold(), clients, w0, test, rounds=1)
        for x, y in zip(a["weights"], b["weights"]):
            np.testing.assert_allclose(x, y, atol=1e-12)

    def test_scaffold_server_variate_is_mean_of_client_deltas(self):
        clients, test, w0 = federation()
        strat = Scaffold()
        simulate(strat, clients, w0, rounds=1, epochs=2, lr=0.05, test=test)
        cfg = FitConfig(round=1, epochs=2, lr=0.05, c_global=[np.zeros_like(a) for a in w0])
        for c in clients:
            c.reset()                                       # every client starts from a zero variate, as in round 1
        deltas = [c.fit(w0, cfg).extras["c_delta"] for c in clients]
        for i in range(4):
            np.testing.assert_allclose(strat.c_global[i], np.mean([d[i] for d in deltas], axis=0), atol=1e-12)

    def test_adaptive_weight_is_n_times_floored_validation_accuracy(self):
        from fedplug.types import FitResult
        s = Adaptive()
        s.start({"a": 10}, [np.zeros(1)])
        self.assertAlmostEqual(s.weight(FitResult("a", [np.zeros(1)], 100, {"val_acc": 0.5})), 50.0)
        self.assertAlmostEqual(s.weight(FitResult("a", [np.zeros(1)], 100, {"val_acc": 0.0})), 5.0)


class TestFedPer(unittest.TestCase):
    def test_head_is_never_uploaded_and_stays_local(self):
        clients, test, w0 = federation()
        c = clients[0]
        c.reset()
        cfg = FitConfig(round=1, epochs=1, lr=0.05, local_idx=(2, 3))
        res = c.fit(w0, cfg)
        self.assertIsNone(res.weights[2])
        self.assertIsNone(res.weights[3])
        self.assertIsNotNone(res.weights[0])
        first_head = c._head[2].copy()
        c.fit(w0, cfg.with_(round=2))                       # head carries over between rounds
        self.assertFalse(np.allclose(first_head, c._head[2]))

    def test_global_tensors_for_the_head_are_untouched_by_aggregation(self):
        clients, test, w0 = federation()
        out = simulate(FedPer(), clients, w0, rounds=3, epochs=1, lr=0.05, test=test)
        np.testing.assert_array_equal(out["weights"][2], w0[2])
        np.testing.assert_array_equal(out["weights"][3], w0[3])
        self.assertFalse(np.allclose(out["weights"][0], w0[0]))


class TestRunsAreIndependent(unittest.TestCase):
    """Regression for the live-demo bug: state from one run must not leak into the next."""

    def test_second_run_on_same_objects_is_identical(self):
        for make in (Scaffold, FedPer, lambda: ConfoundAware(mode="chance_corrected")):
            clients, test, w0 = federation(nuis=True)
            strat = make()
            a = simulate(strat, clients, w0, rounds=4, epochs=2, lr=0.05, test=test)
            b = simulate(strat, clients, w0, rounds=4, epochs=2, lr=0.05, test=test)
            self.assertEqual([h["acc"] for h in a["history"]], [h["acc"] for h in b["history"]], make)

    def test_same_seed_same_result_different_seed_differs(self):
        clients, test, w0 = federation()
        a = simulate(FedAvg(), clients, w0, rounds=3, test=test, seed=1)
        b = simulate(FedAvg(), clients, w0, rounds=3, test=test, seed=1)
        c = simulate(FedAvg(), clients, w0, rounds=3, test=test, seed=2)
        np.testing.assert_array_equal(a["weights"][0], b["weights"][0])
        self.assertFalse(np.allclose(a["weights"][0], c["weights"][0]))


class TestConfoundProbe(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.y = rng.integers(0, 3, 400)
        self.noise = rng.normal(0, 1, (400, 3))
        self.leaky = self.noise.copy()
        self.leaky[:, 0] += 3.0 * (self.y - 1)

    def test_single_class_client_keeps_full_weight(self):
        for mode in ("legacy", "chance_corrected"):
            self.assertEqual(dampening(self.noise[:50], np.zeros(50, int), mode), (1.0, None))

    def test_leaky_nuisance_is_cut_by_both_modes(self):
        for mode in ("legacy", "chance_corrected"):
            self.assertLess(dampening(self.leaky, self.y, mode)[0], 0.6, mode)

    def test_legacy_cuts_a_clean_multiclass_client_but_corrected_does_not(self):
        """The thesis section 6.3 flaw, reproduced: pure-noise nuisance, three classes."""
        legacy, _ = dampening(self.noise, self.y, "legacy")
        corrected, excess = dampening(self.noise, self.y, "chance_corrected")
        self.assertLess(legacy, 0.8)               # in-sample accuracy above 1/3 is read as confounding
        self.assertGreater(corrected, 0.85)        # held-out accuracy above the majority rate is about zero
        self.assertLess(excess, 0.15)

    def test_legacy_matches_the_live_demo_implementation(self):
        spec = importlib.util.spec_from_file_location("live_core", os.path.join(ROOT, "live", "fl_core.py"))
        live = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(live)
        for nuis in (self.noise, self.leaky):
            a, sa = dampening(nuis, self.y, "legacy")
            b, sb = live.confound_probe(nuis, self.y)
            self.assertAlmostEqual(a, b, places=12)
            self.assertAlmostEqual(sa, sb, places=12)

    def test_client_without_nuisance_features_fails_loudly(self):
        clients, test, w0 = federation(nuis=False)
        with self.assertRaises(AssertionError):
            simulate(ConfoundAware(), clients, w0, rounds=1, test=test)


class TestCsvLoading(unittest.TestCase):
    def test_sites_load_from_csv_and_train(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for s in range(3):
                X, y = blobs(s, 90, classes=[s, (s + 1) % 3])
                df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
                df["diagnosis"] = np.array(["a", "b", "c"])[y]
                df["batch"] = np.random.default_rng(s).normal(size=len(y))
                p = os.path.join(tmp, f"site_{s}.csv")
                df.to_csv(p, index=False)
                paths.append(p)
            clients = clients_from_csvs(paths, "diagnosis", ["a", "b", "c"], nuisance_cols=["batch"])
            self.assertEqual([c.id for c in clients], ["site_0", "site_1", "site_2"])
            self.assertEqual(clients[0].Xtr.shape[1], 6)                 # label and nuisance columns excluded
            self.assertEqual(clients[0].n_examples + len(clients[0].yva), 90)
            Xt, yt = blobs(5, 200)
            out = simulate(FedAvg(), clients, init_mlp(6, 8, 3), rounds=5, test=(Xt, yt))
            self.assertGreater(out["final_acc"], 0.5)

    def test_constant_columns_do_not_blow_up_the_scaler(self):
        """Regression: a column that is constant in the reference sample (std 0) must not become ~1e9 elsewhere."""
        from fedplug.adapters import apply_scaler
        ref = np.array([[0.0, 1.0], [0.0, 3.0]])
        scaled = apply_scaler(np.array([[5.0, 2.0]]), (ref.mean(0), ref.std(0)))
        self.assertTrue(np.all(np.abs(scaled) < 100), scaled)
        self.assertAlmostEqual(float(scaled[0, 1]), 0.0)

    def test_unknown_label_is_refused(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "s.csv")
            pd.DataFrame({"f": [1.0, 2.0], "y": ["a", "zzz"]}).to_csv(p, index=False)
            with self.assertRaises(AssertionError):
                clients_from_csvs([p], "y", ["a", "b"])


class TestWhatLeavesTheClient(unittest.TestCase):
    def test_an_update_carries_no_row_level_data(self):
        clients, test, w0 = federation(nuis=True)
        for strat in (FedAvg(), FedPer(), Scaffold(), ConfoundAware(mode="chance_corrected")):
            strat.start({c.id: c.n_examples for c in clients}, w0)
            cfg = strat.configure_fit(1, FitConfig(round=1))
            for c in clients:
                res = c.fit(w0, cfg)
                n = c.n_examples
                arrays = [a for a in list(res.weights) + list(res.extras.get("c_delta", [])) if a is not None]
                # every uploaded array has the shape of a model tensor, never one row per local example
                self.assertTrue(all(a.shape == w0[i].shape for i, a in enumerate(arrays) if i < 4))
                self.assertTrue(all(n not in a.shape or a.shape in {w.shape for w in w0} for a in arrays))
                scalars = {**res.metrics, **{k: v for k, v in res.extras.items() if k != "c_delta"}}
                self.assertTrue(all(np.ndim(v) == 0 or v is None for v in scalars.values()), scalars)


if __name__ == "__main__":
    unittest.main()
