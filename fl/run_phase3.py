"""
Phase 3 / 3b -- built on FedProx, the real Phase 2 leader (94.3%), picked
the same objective way Phase 0b's architecture winner was picked: highest
real accuracy, no separate judgment call needed.

Two real ablations against the already-completed FedProx run (reused
directly as the "fixed weighting" baseline -- no need to rerun it):

  adaptive  -- client weight = n_examples * that client's own local
               validation accuracy this round, instead of n_examples alone.
               Clients whose update actually generalizes on their own
               held-out data get proportionally more say; a client that
               produced a poor local update doesn't drag the average down
               as hard. This is Phase 3's "adaptive client-weighting policy".

  confound  -- client weight = n_examples * confound_dampening (see
               confound_probe.py), computed fresh each round on that
               client's real local pool. This is Phase 3b's Confound-Aware
               Federated Aggregation, the custom 6th mechanism.

Both reuse FedProx's exact local step (local_train.py, proximal_mu=0.01) --
only the aggregation weighting differs from the completed FedProx run.

  agent     -- agent-based client/modality coordination (agent_policy.py, Practicum Part 1 Section IV-C):
               client weight = n_examples * a boost the agent adapts each round so under-represented
               clients/modalities in the recent aggregate are up-weighted. Same FedProx local step.
               `--agent-gain 0` freezes every boost at 1 and reproduces the fixed-weighting FedProx run.

Usage: python run_phase3.py --variant {adaptive,confound,agent} [--rounds 15]
"""
import argparse
import json
import os
import time

import torch

from agent_policy import CoordinationAgent
from confound_probe import confound_dampening
from data import BrainMRIDataset, CLIENT_NAMES, PREPROCESS_TRAIN, PREPROCESS_VAL, load_client_split, load_shared_test_set
from local_train import LR, evaluate, local_train
from model import clone_state, load_state, new_model

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")
HISTORY_DIR = os.path.join(HERE, "history")
RA_EXP_2 = r"C:\Users\tejan\OneDrive\Desktop\drive\ra exp 2"
PROXIMAL_MU = 0.01  # matches the completed FedProx run exactly


def load_all_clients():
    clients = {}
    for name in CLIENT_NAMES:
        tr_rows, va_rows = load_client_split(name)
        clients[name] = {
            "train_ds": BrainMRIDataset(tr_rows, PREPROCESS_TRAIN),
            "val_ds": BrainMRIDataset(va_rows, PREPROCESS_VAL) if va_rows else None,
            "train_rows": tr_rows,  # real rows (path/class), needed by the confound probe
        }
    return clients


def weighted_average(states_and_weights):
    total_w = sum(w for _, w in states_and_weights)
    keys = list(states_and_weights[0][0].keys())
    return {k: sum(s[k] * w for s, w in states_and_weights) / total_w for k in keys}


def run(variant, rounds, tag=None, agent_kwargs=None):
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(HISTORY_DIR, exist_ok=True)
    tag = tag or f"phase3_{variant}"

    print(f"=== Phase 3 experiment: {variant} | rounds={rounds} proximal_mu={PROXIMAL_MU} ===")

    model = new_model()
    global_state = clone_state(model)
    shared_test_ds = BrainMRIDataset(load_shared_test_set(), PREPROCESS_VAL)
    clients = load_all_clients()
    for name, c in clients.items():
        print(f"  client {name}: train={len(c['train_ds'])} val={len(c['val_ds']) if c['val_ds'] else 0}")

    agent = None
    if variant == "agent":
        agent = CoordinationAgent({name: len(c["train_ds"]) for name, c in clients.items()}, **(agent_kwargs or {}))
        print(f"  agent: {agent_kwargs or {}} targets={ {k: round(v, 3) for k, v in agent.target.items()} }")

    history = []
    start_round = 1
    resume_path = os.path.join(CKPT_DIR, f"{tag}_resume.pth")
    if os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        global_state, history = ckpt["global_state"], ckpt["history"]
        if agent is not None:
            agent.load_state_dict(ckpt["agent_state"])
        start_round = ckpt["round"] + 1
        print(f"Resuming {tag} from round {start_round} (found {resume_path})")
        if start_round > rounds:
            print(f"Already completed {ckpt['round']}/{rounds} rounds -- nothing to do.")
            return

    t_start = time.time()
    for rnd in range(start_round, rounds + 1):
        t_round = time.time()
        round_updates, fit_metrics, confound_scores = [], [], {}
        plan = agent.plan_round(rnd) if agent is not None else None
        applied = {}

        for name in CLIENT_NAMES:
            train_ds = clients[name]["train_ds"]
            if len(train_ds) == 0:
                continue
            if plan is not None and name not in plan.selected:
                continue
            t_client = time.time()
            load_state(model, global_state)
            state, n, metrics = local_train(model, train_ds, local_epochs=1, lr=LR, proximal_mu=PROXIMAL_MU)

            if variant == "adaptive":
                val_res = evaluate(model, clients[name]["val_ds"])
                weight = n * max(val_res["accuracy"], 0.05)  # floor so one bad round can't zero a client out
                metrics["val_acc_this_round"] = val_res["accuracy"]
            elif variant == "confound":
                dampening, score = confound_dampening(clients[name]["train_rows"], RA_EXP_2)
                weight = n * dampening
                confound_scores[name] = score
                metrics["confound_score"] = score
                metrics["dampening"] = dampening
            elif variant == "agent":
                weight = plan.weights[name]
                metrics["agent_boost"] = plan.boosts[name]
            else:
                raise ValueError(f"unknown variant: {variant}")

            applied[name] = weight
            round_updates.append((state, weight))
            fit_metrics.append({"client": name, **metrics})
            print(f"    [{name}] n={n} weight={weight:.1f} loss={metrics['train_loss']:.4f} "
                  f"({time.time()-t_client:.1f}s)", flush=True)

        global_state = weighted_average(round_updates)
        load_state(model, global_state)
        round_eval = evaluate(model, shared_test_ds)

        elapsed = time.time() - t_round
        print(f"  Round {rnd:3d}/{rounds} | shared-test acc={round_eval['accuracy']:.4f} | {elapsed:.1f}s")
        entry = {"round": rnd, "eval": round_eval, "fit_metrics": fit_metrics, "elapsed_sec": elapsed}
        if agent is not None:
            agent.observe(rnd, applied)
            entry["agent"] = {"selected": plan.selected, "weights": plan.weights, "boosts": plan.boosts,
                              "representation_before": plan.representation,
                              "representation_after": dict(agent.rep)}
        history.append(entry)

        with open(os.path.join(HISTORY_DIR, f"{tag}_history.json"), "w") as f:
            json.dump(history, f, indent=2)
        torch.save({"round": rnd, "global_state": global_state, "history": history,
                    "agent_state": agent.state_dict() if agent is not None else None}, resume_path)

    total_elapsed = time.time() - t_start
    print(f"=== {variant} complete in {total_elapsed/60:.1f} min ===")
    torch.save({"variant": variant, "rounds": rounds, "global_state": global_state,
                "final_eval": history[-1]["eval"] if history else None},
               os.path.join(CKPT_DIR, f"fl_{tag}_final.pth"))
    print(f"Saved checkpoint: fl_{tag}_final.pth")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["adaptive", "confound", "agent"])
    ap.add_argument("--agent-gain", type=float, default=0.5)
    ap.add_argument("--agent-decay", type=float, default=0.7)
    ap.add_argument("--agent-max-boost", type=float, default=4.0)
    ap.add_argument("--agent-participation", type=float, default=1.0)
    ap.add_argument("--agent-seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()
    run(args.variant, args.rounds, args.tag,
        agent_kwargs=dict(gain=args.agent_gain, decay=args.agent_decay, max_boost=args.agent_max_boost,
                          participation=args.agent_participation, seed=args.agent_seed)
        if args.variant == "agent" else None)
