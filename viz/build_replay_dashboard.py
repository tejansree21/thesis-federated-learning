"""
Builds viz/replay_dashboard.html: a self-contained (no network, no CDN) replay of the REAL logged federated runs
in fl/history/ plus the RQ1 AUCs and the RQ3 privacy sweep. Nothing is trained here. The only non-logged
content is the coordination-agent panel, which replays fl/agent_policy.py on the real client sizes and is
labelled "simulated" in the page.

  python viz/build_replay_dashboard.py            -> viz/replay_dashboard.html

Aggregation weights are not stored in the histories; they are re-derived from what is logged, exactly as the
training code computed them (fl/run_experiment.py, fl/run_phase3.py):
  FedAvg / FedProx / FedPer / SCAFFOLD   weight = n_train (image count of the client's training split)
  Adaptive                               weight = n_train * max(local validation accuracy this round, 0.05)
  Confound-aware                         weight = n_train * dampening (logged per client per round)
"""
import json
import math
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fl"))
from agent_policy import CoordinationAgent, SOURCE_TYPE  # noqa: E402

HIST = os.path.join(ROOT, "fl", "history")

CLIENTS = [  # id, short label, modality group, class content (data/clients/partition_summary.json)
    ("kaggle_nickparvar", "Kaggle (Nickparvar)", "2d_public", "all 4 classes, balanced"),
    ("kaggle_sartaj_br35h", "Kaggle (Sartaj+BR35H)", "2d_public", "all 4 classes, notumor-heavy"),
    ("cheng_figshare", "Cheng (Figshare)", "2d_public", "glioma / meningioma / pituitary"),
    ("utsw_glioma", "UTSW", "3d_derived", "glioma only"),
    ("openneuro_eu_gbm", "OpenNeuro EU-GBM", "3d_derived", "glioma only"),
    ("upenn_gbm_train", "UPenn-GBM", "3d_derived", "glioma only"),
    ("remind_glioma", "ReMIND", "3d_derived", "glioma only"),
    ("aomic_notumor", "AOMIC", "3d_derived", "no tumour only"),
]
# image count of each client's TRAINING split, as printed by run_phase3.py / run_experiment.py at run start
# (fl/seed_variance_logs/*.log: "client <name>: train=<n> val=<n>")
N_TRAIN = {"kaggle_nickparvar": 4760, "kaggle_sartaj_br35h": 3715, "cheng_figshare": 2593, "utsw_glioma": 4248,
           "openneuro_eu_gbm": 2140, "upenn_gbm_train": 2027, "remind_glioma": 271, "aomic_notumor": 4944}

MECHS = [  # id, name, history prefix, what travels each round, aggregation rule shown in the UI
    ("fedavg", "FedAvg", "fedavg", "weights update",
     "Server averages the clients' updated weights, each weighted by its image count."),
    ("fedprox", "FedProx", "fedprox", "weights update",
     "Same averaging as FedAvg; each client's local training adds a proximal penalty that keeps it near the global model."),
    ("fedper", "FedPer", "fedper", "backbone update only",
     "Only the shared backbone is averaged. Each hospital keeps its own classification head and never sends it."),
    ("adaptive", "Adaptive weighting", "phase3_adaptive", "weights update",
     "FedProx local step; each client's weight = image count x its own validation accuracy that round."),
    ("confound", "Confound-aware", "phase3_confound", "weights update",
     "FedProx local step; weight = image count x dampening, where dampening = max(0.2, 1 - accuracy of a probe "
     "that predicts the label from file size, aspect ratio and JPEG ratio). Single-class clients get 1.0."),
    ("scaffold", "SCAFFOLD", "scaffold", "update + control variate",
     "Each client also keeps and sends a control variate that corrects its local gradient steps (plain SGD, lr 1e-3)."),
]
SEEDS = {"1": "", "2": "_seed2", "3": "_seed3"}


def clean(x):
    """NaN/inf -> None so the page can tell 'not a number' from a number (json has no NaN)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def load(prefix, seed_sfx):
    with open(os.path.join(HIST, f"{prefix}{seed_sfx}_history.json")) as f:
        return json.load(f)


def weight_for(mech, n, m):
    if mech == "adaptive":
        return n * max(m["val_acc_this_round"], 0.05)
    if mech == "confound":
        return n * m["dampening"]
    return float(n)


runs = {}
for mech, _, prefix, _, _ in MECHS:
    runs[mech] = {}
    for seed, sfx in SEEDS.items():
        rounds = []
        for r in load(prefix, sfx):
            ev = r["eval"]
            per_client = {}
            weights = {}
            for m in r["fit_metrics"]:
                cid = m["client"]
                tl = m.get("train_loss")
                per_client[cid] = {
                    "loss": clean(tl), "nan": tl is None or (isinstance(tl, float) and not math.isfinite(tl)),
                    "val_acc": m.get("val_acc_this_round"), "damp": m.get("dampening"),
                    "score": m.get("confound_score"),
                }
                weights[cid] = weight_for(mech, N_TRAIN[cid], m)
            rounds.append({
                "r": r["round"], "acc": ev["accuracy"] * 100,
                "loss": clean(ev.get("loss")), "loss_nan": ev.get("loss") is not None and not math.isfinite(ev["loss"]),
                "clients": per_client, "weights": weights,
                "client_acc": {k: v * 100 for k, v in ev.get("per_client_accuracy", {}).items()} or None,
            })
        runs[mech][seed] = rounds

# ------------------------------------------------------------------ RQ3 (single run per epsilon, 3 rounds)
rq3 = []
for tag, label in (("1.0", "ε = 1"), ("3.0", "ε = 3"), ("8.0", "ε = 8"), ("inf", "ε = ∞ (no privacy)")):
    h = load(f"rq3_eps{tag}", "")
    per_round = []                       # [min, max] accountant epsilon over the 8 hospitals, after each round
    for r in h:
        v = [m["epsilon_spent"] for m in r["fit_metrics"] if m.get("epsilon_spent") is not None]
        per_round.append([min(v), max(v)] if v else None)
    first = [m["epsilon_spent"] for m in h[-1]["fit_metrics"] if m["client"] == "kaggle_nickparvar"
             and m.get("epsilon_spent") is not None]
    rq3.append({"label": label, "acc": [r["eval"]["accuracy"] * 100 for r in h], "spent_rounds": per_round,
                "spent_first_client": first[0] if first else None})

# ------------------------------------------------------------------ RQ1 AUC (3 seeds; sample SD n-1)
with open(os.path.join(ROOT, "data", "rq1_results_multiseed.json")) as f:
    ms = json.load(f)
auc = {"central": ms["centralized_v5"]["auc"], "mechs": {}}
for key, mech in (("fedavg", "fedavg"), ("fedprox", "fedprox"), ("fedper", "fedper"),
                  ("adaptive", "adaptive"), ("confound", "confound")):
    v = list(ms[key]["per_seed_auc"].values())
    auc["mechs"][mech] = {"seeds": v, "mean": st.mean(v), "sd": st.stdev(v)}
auc["mechs"]["scaffold"] = None

# ------------------------------------------------------------------ simulated agent policy (agent_policy.py)
sizes = dict(N_TRAIN)
agent_kw = dict(gain=0.5, decay=0.7, max_boost=4.0)
agent = CoordinationAgent(sizes, **agent_kw)
sim = []
for r in range(1, 16):
    p = agent.plan_round(r)
    agent.observe(r, p.weights)
    sim.append({"r": r, "weights": p.weights, "boosts": p.boosts, "rep": dict(agent.rep)})
fixed_mod = agent.modality_shares({c: n / sum(sizes.values()) for c, n in sizes.items()})


def mod_shares(w):
    t = sum(w.values())
    return agent.modality_shares({c: v / t for c, v in w.items()})


for s in sim:
    s["modality"] = mod_shares(s["weights"])
runs["agent"] = {"sim": sim}

data = {
    "clients": [{"id": i, "label": l, "modality": m, "classes": c, "n": N_TRAIN[i]} for i, l, m, c in CLIENTS],
    "mechs": [{"id": i, "name": n, "uploads": u, "rule": rule, "simulated": False} for i, n, _, u, rule in MECHS]
             + [{"id": "agent", "name": "Agent policy (simulated)", "uploads": "weights update",
                 "rule": "FedProx local step; an agent re-weights clients so under-represented sources/modalities "
                         "gain weight. SIMULATED: this replays fl/agent_policy.py on the real client sizes; "
                         "it was never trained.", "simulated": True}],
    "runs": runs, "rq3": rq3, "auc": auc,
    "agent": {"kwargs": agent_kw, "fixed_modality": fixed_mod,
              "target_modality": {g: 1.0 / len(set(SOURCE_TYPE.values())) for g in set(SOURCE_TYPE.values())}},
}

with open(os.path.join(ROOT, "viz", "template.html"), encoding="utf-8") as f:
    html = f.read()
assert "/*__DATA__*/null" in html
out = html.replace("/*__DATA__*/null", json.dumps(data, allow_nan=False, separators=(",", ":")))
dst = os.path.join(ROOT, "viz", "replay_dashboard.html")
with open(dst, "w", encoding="utf-8") as f:
    f.write(out)
print(f"wrote {dst} ({len(out) / 1024:.0f} KB)")
