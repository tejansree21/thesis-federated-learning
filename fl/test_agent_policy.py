"""
Tests for fl/agent_policy.py and its `--variant agent` wiring in run_phase3.py. Nothing here trains a
model: the policy tests are pure arithmetic over the real client sizes, and the integration test runs the
real run_phase3.run() loop against stub modules (tiny Linear model, fake local_train/evaluate), so the
round/aggregate/checkpoint/resume plumbing is exercised without touching data or a GPU.

Run:  python test_agent_policy.py        (or: python -m pytest test_agent_policy.py)
"""
import json
import math
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from agent_policy import SOURCE_TYPE, CoordinationAgent  # noqa: E402

with open(os.path.join(HERE, "..", "data", "clients", "partition_summary.json")) as f:
    SIZES = {k: v["n_images"] for k, v in json.load(f).items()}
TOTAL = sum(SIZES.values())


def run_rounds(agent, n):
    """Feed the agent its own plans back as if every selected client's update was aggregated."""
    plans = []
    for r in range(1, n + 1):
        plan = agent.plan_round(r)
        agent.observe(r, plan.weights)
        plans.append(plan)
    return plans


def shares(weights):
    t = sum(weights.values())
    return {c: w / t for c, w in weights.items()}


# ---------------------------------------------------------------- policy
def test_sizes_match_partition():
    assert TOTAL == 29099 and set(SIZES) == set(SOURCE_TYPE) and len(SIZES) == 8


def test_gain_zero_is_exactly_fixed_data_volume_weighting():
    agent = CoordinationAgent(SIZES, gain=0.0)
    for plan in run_rounds(agent, 15):
        assert plan.selected == list(SIZES)
        assert plan.weights == {c: float(n) for c, n in SIZES.items()}


def test_targets_are_modality_balanced_and_sum_to_one():
    agent = CoordinationAgent(SIZES)
    assert math.isclose(sum(agent.target.values()), 1.0)
    m = agent.modality_shares(agent.target)
    assert all(math.isclose(v, 0.5) for v in m.values()), m
    d = agent.modality_shares({c: n / TOTAL for c, n in SIZES.items()})
    assert abs(d["2d_public"] - 0.448) < 0.001 and abs(d["3d_derived"] - 0.552) < 0.001, d


def test_sampling_prob_is_inverse_to_representation():
    agent = CoordinationAgent(SIZES)
    base = agent.sampling_probs()
    assert math.isclose(sum(base.values()), 1.0)
    agent.rep["remind_glioma"] *= 0.1       # starve one client's recent representation ...
    agent.rep["utsw_glioma"] *= 3.0         # ... and flood another's
    after = agent.sampling_probs()
    assert after["remind_glioma"] > base["remind_glioma"] and after["utsw_glioma"] < base["utsw_glioma"]
    # same group, so p ratio = (target/rep) ratio: strictly ordered by representation
    assert after["remind_glioma"] / after["utsw_glioma"] > base["remind_glioma"] / base["utsw_glioma"]


def test_boosts_rise_for_underrepresented_fall_for_overrepresented_and_stay_capped():
    agent = CoordinationAgent(SIZES, gain=0.5, max_boost=4.0)
    plans = run_rounds(agent, 40)
    last = plans[-1].boosts
    vol = {c: n / TOTAL for c, n in SIZES.items()}
    # only RELATIVE boosts matter (a common factor cancels in the weighted average), so compare each
    # boost with the volume-weighted mean boost
    mean_boost = sum(SIZES[c] * last[c] for c in SIZES) / TOTAL
    for c in SIZES:
        if agent.target[c] > vol[c] * 1.05:
            assert last[c] > mean_boost, (c, last[c], mean_boost)
        if agent.target[c] < vol[c] * 0.95:
            assert last[c] < mean_boost, (c, last[c], mean_boost)
    for p in plans:
        assert all(0.25 - 1e-9 <= b <= 4.0 + 1e-9 for b in p.boosts.values())
        assert all(math.isfinite(w) and w > 0 for w in p.weights.values())


def test_converges_to_modality_balanced_shares_without_oscillation():
    agent = CoordinationAgent(SIZES, gain=0.5, decay=0.7, max_boost=4.0)
    plans = run_rounds(agent, 30)
    final = shares(plans[-1].weights)
    m = agent.modality_shares(final)
    assert abs(m["2d_public"] - 0.5) < 0.02 and abs(m["3d_derived"] - 0.5) < 0.02, m
    # monotone approach: the modality-share error never grows by more than noise after round 3
    err = [abs(agent.modality_shares(shares(p.weights))["2d_public"] - 0.5) for p in plans]
    assert all(b <= a + 0.01 for a, b in zip(err[3:], err[4:])), err


def test_partial_participation_selects_m_distinct_and_favours_underrepresented():
    agent = CoordinationAgent(SIZES, participation=0.5, seed=1)
    counts = {c: 0 for c in SIZES}
    for r in range(1, 401):
        plan = agent.plan_round(r)
        assert len(plan.selected) == 4 and len(set(plan.selected)) == 4
        assert set(plan.weights) == set(plan.selected)
        agent.observe(r, plan.weights)
        for c in plan.selected:
            counts[c] += 1
    # the feedback loop must keep every client in play over a long horizon (nobody starved out)
    assert min(counts.values()) > 40, counts


def test_state_roundtrip_gives_identical_future_plans():
    a = CoordinationAgent(SIZES, participation=0.5, seed=7)
    run_rounds(a, 5)
    saved = a.state_dict()
    b = CoordinationAgent(SIZES, participation=0.5, seed=7)
    b.load_state_dict(saved)
    for r in range(6, 12):
        pa, pb = a.plan_round(r), b.plan_round(r)
        assert pa.selected == pb.selected and pa.weights == pb.weights
        a.observe(r, pa.weights)
        b.observe(r, pb.weights)


def test_rejects_bad_input():
    for bad in ({}, {"a": 0}):
        try:
            CoordinationAgent(bad, source_type={"a": "x"})
        except AssertionError:
            continue
        raise AssertionError("accepted invalid client sizes")
    try:
        CoordinationAgent(SIZES, source_type={"kaggle_nickparvar": "2d_public"})
    except AssertionError:
        return
    raise AssertionError("accepted a client with no modality group")


# ---------------------------------------------------------------- run_phase3 wiring (stubbed, no training)
def _import_run_phase3_with_stubs():
    import torch

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    names = list(SIZES)
    mod("confound_probe", confound_dampening=lambda rows, base_dir, seed=42: (1.0, None))
    mod("data", BrainMRIDataset=lambda rows, tf=None: list(rows), CLIENT_NAMES=names, PREPROCESS_TRAIN=None,
        PREPROCESS_VAL=None,
        load_client_split=lambda name: ([{"c": name}] * SIZES[name], [{"c": name}] * 10),
        load_shared_test_set=lambda: [{}] * 5)

    def fake_local_train(model, ds, local_epochs=1, lr=0.0, proximal_mu=0.0):
        torch.manual_seed(len(ds))
        state = {k: v.detach().clone() + 0.01 * torch.randn_like(v) for k, v in model.state_dict().items()}
        return state, len(ds), {"train_loss": 0.1}

    mod("local_train", LR=1e-5, evaluate=lambda model, ds: {"loss": 0.0, "accuracy": 0.5, "n": len(ds)},
        local_train=fake_local_train)
    mod("model", new_model=lambda: torch.nn.Linear(3, 2),
        clone_state=lambda m: {k: v.detach().clone() for k, v in m.state_dict().items()},
        load_state=lambda m, s: m.load_state_dict(s))
    sys.modules.pop("run_phase3", None)
    import run_phase3
    tmp = tempfile.mkdtemp()
    run_phase3.CKPT_DIR = os.path.join(tmp, "ckpt")
    run_phase3.HISTORY_DIR = os.path.join(tmp, "hist")
    return run_phase3


def _hist(rp, tag):
    with open(os.path.join(rp.HISTORY_DIR, f"{tag}_history.json")) as f:
        return json.load(f)


def test_run_phase3_agent_variant_end_to_end_stubbed():
    rp = _import_run_phase3_with_stubs()
    kw = dict(gain=0.5, decay=0.7, max_boost=4.0, participation=1.0, seed=0)
    rp.run("agent", 6, "agent_full", agent_kwargs=kw)
    full = _hist(rp, "agent_full")
    assert [h["round"] for h in full] == [1, 2, 3, 4, 5, 6]
    assert all(set(h["agent"]["selected"]) == set(SIZES) for h in full)
    assert all("agent_boost" in m for h in full for m in h["fit_metrics"])

    # interrupt after 3 rounds, resume to 6: identical weights/boosts to the uninterrupted run
    rp.run("agent", 3, "agent_split", agent_kwargs=kw)
    rp.run("agent", 6, "agent_split", agent_kwargs=kw)
    split = _hist(rp, "agent_split")
    assert [h["agent"]["weights"] for h in split] == [h["agent"]["weights"] for h in full]

    # gain 0 reproduces fixed data-volume weighting inside the real loop
    rp.run("agent", 3, "agent_zero", agent_kwargs=dict(kw, gain=0.0))
    for h in _hist(rp, "agent_zero"):
        assert h["agent"]["weights"] == {c: float(n) for c, n in SIZES.items()}

    # partial participation trains only the selected clients
    rp.run("agent", 3, "agent_part", agent_kwargs=dict(kw, participation=0.5))
    for h in _hist(rp, "agent_part"):
        assert len(h["agent"]["selected"]) == 4
        assert {m["client"] for m in h["fit_metrics"]} == set(h["agent"]["selected"])


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
