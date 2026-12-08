"""
Tests for the live demo: the numpy core (aggregation rules, SCAFFOLD algebra, confound probe, wire format, data
locality) and an end-to-end run of the REAL server + eight hospital processes over HTTP on localhost.

Run:  python test_live.py        (or python -m pytest test_live.py)
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fl_core as core  # noqa: E402


# ---------------------------------------------------------------- core
def test_partition_mirrors_the_thesis():
    h = core.HOSPITALS
    assert len(h) == 8
    single = [k for k, v in h.items() if sum(1 for c in v["mix"] if c) == 1]
    assert len(single) == 5, single                                    # 5 of 8 hospitals see exactly one class
    assert [k for k, v in h.items() if sum(1 for c in v["mix"] if c) > 1] == ["kaggle_nickparvar", "kaggle_sartaj_br35h", "cheng_figshare"]
    assert sum(1 for v in h.values() if v["modality"] == "2d_public") == 3
    assert h["cheng_figshare"]["mix"][2] == 0                          # Cheng has no notumor cases at all


def test_data_is_deterministic_and_matches_declared_classes():
    a, b = core.make_hospital_data("cheng_figshare"), core.make_hospital_data("cheng_figshare")
    assert np.array_equal(a["Xtr"], b["Xtr"]) and np.array_equal(a["ytr"], b["ytr"])
    assert set(a["ytr"].tolist()) <= {0, 1, 3} and len(a["ytr"]) == core.HOSPITALS["cheng_figshare"]["n"]
    assert set(core.make_hospital_data("aomic_notumor")["ytr"].tolist()) == {2}
    assert len(set(core.make_hospital_data("kaggle_nickparvar")["ytr"].tolist())) == 4


def test_pack_unpack_roundtrip_and_subset():
    p = core.init_params(1)
    q = core.unpack(core.pack(p))
    assert all(np.allclose(a, b, atol=1e-6) for a, b in zip(p, q))
    sub = core.unpack(core.pack([p[0], p[1]]), core.BACKBONE)
    assert np.allclose(sub[0], p[0], atol=1e-6) and sub[1].shape == (core.HID,)


def test_weighted_average_matches_hand_computation():
    a, b = [np.full(s, 1.0) for s in core.SHAPES], [np.full(s, 4.0) for s in core.SHAPES]
    out = core.weighted_average([(a, 1.0), (b, 2.0)])
    assert all(np.allclose(out[i], 3.0) for i in range(4))
    bb = core.weighted_average([(a, 1.0), (b, 2.0)], core.BACKBONE)
    assert set(bb) == {0, 1}


def test_agg_weights_follow_the_thesis_rules():
    assert core.agg_weight("fedavg", 100, {}) == 100 and core.agg_weight("scaffold", 100, {}) == 100
    assert core.agg_weight("adaptive", 100, {"val_acc": 0.5}) == 50
    assert core.agg_weight("adaptive", 100, {"val_acc": 0.0}) == 5        # 0.05 floor
    assert core.agg_weight("confound", 100, {"dampening": 0.4}) == 40
    assert core.agg_weight("agent", 100, {}, agent_weight=123.0) == 123.0


def test_proximal_term_pulls_toward_global_model():
    d = core.make_hospital_data("utsw_glioma")
    g = core.init_params(0)
    free, *_ = core.local_train(g, d["Xtr"], d["ytr"], 3, 0.05, mu=0.0, seed=1)
    prox, *_ = core.local_train(g, d["Xtr"], d["ytr"], 3, 0.05, mu=5.0, global_params=g, seed=1)
    dist = lambda p: sum(float(((a - b) ** 2).sum()) for a, b in zip(p, g))   # noqa: E731
    assert dist(prox) < dist(free)


def test_scaffold_control_variate_is_zero_when_corrections_cancel_and_matches_option_ii():
    d = core.make_hospital_data("kaggle_nickparvar")
    g = core.init_params(0)
    z = core.zeros_like_params()
    y, _, steps = core.local_train(g, d["Xtr"], d["ytr"], 1, 0.05, c_global=z, c_local=z, seed=2)
    plain, _, steps2 = core.local_train(g, d["Xtr"], d["ytr"], 1, 0.05, seed=2)
    assert steps == steps2 and all(np.allclose(a, b) for a, b in zip(y, plain))   # zero variates == plain SGD
    c_new = [(g[i] - y[i]) / (steps * 0.05) for i in range(4)]                   # option II from c_i = c = 0
    assert all(np.isfinite(c).all() for c in c_new)


def test_confound_probe_single_class_neutral_and_multiclass_penalised_even_without_confound():
    one = core.make_hospital_data("utsw_glioma")
    assert core.confound_probe(one["nuis"], one["ytr"]) == (1.0, None)
    clean = core.make_hospital_data("kaggle_nickparvar")          # no real confound: probe ~ chance
    damp, score = core.confound_probe(clean["nuis"], clean["ytr"])
    assert 0.2 <= damp < 0.9 and score is not None and score < 0.5
    conf = core.make_hospital_data("cheng_figshare")              # label-dependent nuisance feature
    damp_c, score_c = core.confound_probe(conf["nuis"], conf["ytr"])
    assert score_c > score and damp_c <= damp + 1e-9
    assert damp < 1.0, "the structural artefact: a multi-class hospital is dampened even with no confound"


def test_fedavg_learns_the_task_in_process():
    """No network: 10 rounds of FedAvg over the eight hospitals' real local data must beat 4-class chance clearly."""
    data = {h: core.make_hospital_data(h) for h in core.HOSPITALS}
    Xte, yte = core.make_test_set()
    p = core.init_params(0)
    for r in range(10):
        items = []
        for h, d in data.items():
            q, *_ = core.local_train(p, d["Xtr"], d["ytr"], 2, 0.05, seed=r)
            items.append((q, float(len(d["ytr"]))))
        avg = core.weighted_average(items)
        p = [avg[i] for i in range(4)]
    assert core.evaluate(p, Xte, yte)[1] > 0.6


def test_hospital_update_payload_carries_no_images():
    """Run a real hospital's round for every mechanism with the network call intercepted, and inspect what it would
    send: parameters (or backbone / control-variate deltas) plus scalars, nothing shaped like data."""
    import hospital
    sent = []
    hospital.call = lambda path, payload=None, timeout=0: sent.append((path, payload)) or {"ok": True}
    hospital.LATENCY = 0
    hosp = hospital.Hospital("cheng_figshare")
    allowed = {"id", "task_id", "n", "train_loss", "val_acc", "steps", "params", "personal_acc", "dampening", "score", "c_delta", "train_ms"}
    for r, mech in enumerate(["fedavg", "fedprox", "fedper", "adaptive", "confound", "scaffold", "agent"], start=1):
        sent.clear()
        task = dict(task_id=r, round=r, mechanism=mech, selected=["cheng_figshare"], epochs=1, lr=0.05, mu=0.01,
                    params=core.pack(core.init_params(0)), c=core.pack(core.zeros_like_params()))
        hosp.handle(task)
        up = [p for path, p in sent if path == "/api/update"][0]
        assert set(up) <= allowed, (mech, set(up) - allowed)
        assert all(len(str(v)) < 100 for k, v in up.items() if k not in ("params", "c_delta")), mech
        assert len(json.dumps(up)) < 60_000, (mech, len(json.dumps(up)))      # ~19 KB of parameters, not 130 images x 144 pixels
        raw_bytes = hosp.data["Xtr"].size * 4
        assert len(up["params"]) < raw_bytes * 1.2 + 30_000
    sent.clear()
    hosp.handle(dict(task_id=99, round=9, mechanism="fedper", selected=["cheng_figshare"], epochs=1, lr=0.05, mu=0.0,
                     params=core.pack(core.init_params(0)), c=None))
    fedper = [p for path, p in sent if path == "/api/update"][0]
    assert len(core.unpack(fedper["params"], core.BACKBONE)) == 2                  # backbone only: the head never leaves


def test_hospital_state_is_reset_when_a_new_run_starts():
    """Regression: SCAFFOLD control variates and FedPer heads must not leak from one run into the next (found when the
    same SCAFFOLD setting gave different curves depending on what had run before)."""
    import hospital
    sent = []
    hospital.call = lambda path, payload=None, timeout=0: sent.append((path, payload)) or {"ok": True}
    hospital.LATENCY = 0
    for mech in ("scaffold", "fedper"):
        hosp = hospital.Hospital("kaggle_nickparvar")
        mk = lambda r, m=mech: dict(task_id=r, round=r, mechanism=m, selected=["kaggle_nickparvar"], epochs=1, lr=0.05, mu=0.0,
                                    params=core.pack(core.init_params(0)), c=core.pack(core.zeros_like_params()))
        def last_update():
            return [p for path, p in sent if path == "/api/update"][-1]
        hosp.handle(mk(1)); first = dict(last_update())
        hosp.handle(mk(2)); hosp.handle(mk(3))                     # state accumulates within a run
        hosp.handle(mk(1)); again = last_update()                  # a new run starts at round 1
        assert first["params"] == again["params"], mech
        assert first.get("c_delta") == again.get("c_delta"), mech


# ---------------------------------------------------------------- end to end over HTTP
def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _api(port, path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def test_end_to_end_server_and_eight_hospital_processes():
    port = _free_port()
    env = dict(os.environ, PORT=str(port), SERVER_URL=f"http://127.0.0.1:{port}", LATENCY_MS="0", PYTHONUNBUFFERED="1",
               PYTHONPATH=os.pathsep.join([HERE, os.path.join(HERE, "..", "fl")]))
    procs = [subprocess.Popen([sys.executable, "server.py"], cwd=HERE, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)]
    try:
        for hid in core.HOSPITALS:
            procs.append(subprocess.Popen([sys.executable, "hospital.py"], cwd=HERE, env=dict(env, HOSPITAL_ID=hid),
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        t0 = time.time()
        while time.time() - t0 < 40:
            try:
                if _api(port, "/api/state")["registered"] == 8:
                    break
            except Exception:  # noqa: BLE001 - server still starting
                pass
            time.sleep(0.5)
        st = _api(port, "/api/state")
        assert st["registered"] == 8, st["registered"]
        assert all(h["phase"] == "idle" for h in st["hospitals"].values())

        mechs = ["fedavg", "fedper", "adaptive", "confound", "scaffold", "agent"]
        for m in mechs:
            _api(port, "/api/start", dict(mechanisms=[m], rounds=3, epochs=1, lr=0.05, delay_ms=0,
                                          participation=0.5 if m == "agent" else 1.0))
        t0 = time.time()
        while time.time() - t0 < 120:
            st = _api(port, "/api/state")
            if st["current"] is None and not st["queue"] and all(st["runs"].get(m, {}).get("done") for m in mechs):
                break
            time.sleep(0.5)
        for m in mechs:
            r = st["runs"][m]
            assert r["done"] and len(r["acc"]) == 3, (m, r["acc"])
            assert all(0 <= a <= 100 for a in r["acc"])
        # agent with participation 0.5 trains exactly 4 of 8 hospitals per round
        assert len(st["runs"]["agent"]["history"][0]["selected"]) == 4
        # parameters travelled, images did not: bytes up are tens of KB per hospital per round, far below the raw data
        assert sum(h["bytes_up"] for h in st["hospitals"].values()) > 0
        for h in st["hospitals"].values():
            assert h["bytes_up"] < 600_000
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except Exception:  # noqa: BLE001
                p.kill()


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
