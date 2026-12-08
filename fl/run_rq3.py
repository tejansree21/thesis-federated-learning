"""
RQ3 -- real privacy curve Acc(epsilon) via DP-SGD (Opacus), built on the
Phase 3 winner (FedProx, see CHECKLIST.md's "Phase 3/3b final verdict").

Real, deliberately reduced sweep: fewer rounds per epsilon than Phase 2/3's
full 15, given DP-SGD's real per-sample-gradient training-time cost (see
CHECKLIST.md's Phase 4/5 entry) -- ROUNDS below is the reduced count, not
a placeholder. epsilon=None is the no-DP control arm (epsilon = infinity),
run at the SAME reduced round count as the real DP arms for a fair
comparison -- not the original 15-round 94.3% headline number.

Usage: python run_rq3.py --epsilon 1        (or 3, 8, or "inf")
       python run_rq3.py --epsilon inf
"""
import argparse
import json
import os
import time

import torch

from data import BrainMRIDataset, CLIENT_NAMES, PREPROCESS_TRAIN, PREPROCESS_VAL, load_client_split, load_shared_test_set
from dp_local_train import get_accountant_state, load_accountant_state, local_train_dp, make_dp_client
from local_train import evaluate
from model import clone_state, load_state, new_model

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")
HISTORY_DIR = os.path.join(HERE, "history")

ROUNDS = 3              # reduced from Phase 2/3's 15 -- see docstring; further reduced from an
                        # initially-planned 5 after the real 1-round timing check (~74 min/round with
                        # 8 real DP clients even at the tuned physical-batch-size of 4)
LOCAL_EPOCHS = 1
PROXIMAL_MU = 0.01      # same real value Phase 2/3's FedProx used
LR = 1e-5
TARGET_DELTA = 1e-5


def weighted_average(states_and_weights, keys=None):
    total_w = sum(w for _, w in states_and_weights)
    keys = keys or list(states_and_weights[0][0].keys())
    return {k: sum(s[k] * w for s, w in states_and_weights) / total_w for k in keys}


def load_all_clients():
    clients = {}
    for name in CLIENT_NAMES:
        tr_rows, va_rows = load_client_split(name)
        clients[name] = BrainMRIDataset(tr_rows, PREPROCESS_TRAIN)
    return clients


def run(epsilon):
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(HISTORY_DIR, exist_ok=True)
    tag = f"rq3_eps{epsilon if epsilon is not None else 'inf'}"

    print(f"=== RQ3: epsilon={epsilon if epsilon is not None else 'inf (no DP)'} | "
          f"rounds={ROUNDS} local_epochs={LOCAL_EPOCHS} proximal_mu={PROXIMAL_MU} ===")

    eval_model = new_model()
    global_state = clone_state(eval_model)
    shared_test_ds = BrainMRIDataset(load_shared_test_set(), PREPROCESS_VAL)
    train_sets = load_all_clients()
    for name, ds in train_sets.items():
        print(f"  client {name}: train={len(ds)}")

    print("  building persistent per-client DP state (one Opacus PrivacyEngine per client, real cumulative "
          "epsilon accounting across all rounds)...", flush=True)
    dp_clients = {}
    for name, ds in train_sets.items():
        if len(ds) == 0:
            continue
        dp_clients[name] = make_dp_client(ds, epsilon, ROUNDS, LOCAL_EPOCHS)

    history = []
    start_round = 1
    resume_path = os.path.join(CKPT_DIR, f"{tag}_resume.pth")
    if os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        global_state = ckpt["global_state"]
        history = ckpt["history"]
        start_round = ckpt["round"] + 1
        # Real bug fix (2026-10-08 overnight review): make_dp_client() above
        # always builds a FRESH PrivacyEngine per client (by design -- see
        # dp_local_train.py's docstring on why models aren't kept
        # GPU-resident across rounds). Before this fix, resuming restored
        # global_state/history but silently dropped every client's real
        # accountant step history from before the resume, so the final
        # reported epsilon only counted rounds trained AFTER the resume --
        # see tests/test_dp_accountant_resume.py for a CPU-only proof.
        # Restore it explicitly here.
        accountant_states = ckpt.get("accountant_states", {})
        for name, client in dp_clients.items():
            load_accountant_state(client, accountant_states.get(name))
        print(f"Resuming {tag} from round {start_round} (found {resume_path}); "
              f"restored real accountant history for {sum(1 for s in accountant_states.values() if s)} client(s)")
        if start_round > ROUNDS:
            print(f"Already completed {ckpt['round']}/{ROUNDS} rounds -- nothing to do.")
            return

    t_start = time.time()
    for rnd in range(start_round, ROUNDS + 1):
        t_round = time.time()
        round_updates, fit_metrics = [], []

        for name, client in dp_clients.items():
            t_client = time.time()
            state, n, metrics = local_train_dp(client, global_state, local_epochs=LOCAL_EPOCHS,
                                                proximal_mu=PROXIMAL_MU, lr=LR)
            round_updates.append((state, n))
            fit_metrics.append({"client": name, **metrics})
            eps_str = f"eps_spent={metrics['epsilon_spent']:.3f}" if metrics["epsilon_spent"] is not None else "eps_spent=inf"
            print(f"    [{name}] n={n} loss={metrics['train_loss']:.4f} {eps_str} ({time.time()-t_client:.1f}s)",
                  flush=True)

        global_state = weighted_average(round_updates)
        load_state(eval_model, global_state)
        round_eval = evaluate(eval_model, shared_test_ds)

        elapsed = time.time() - t_round
        print(f"  Round {rnd:3d}/{ROUNDS} | shared-test acc={round_eval['accuracy']:.4f} | {elapsed:.1f}s")
        history.append({"round": rnd, "eval": round_eval, "fit_metrics": fit_metrics, "elapsed_sec": elapsed})

        with open(os.path.join(HISTORY_DIR, f"{tag}_history.json"), "w") as f:
            json.dump(history, f, indent=2)
        # accountant_states: real per-client Opacus accountant history (see
        # the resume-side fix above) -- must be saved every round, not just
        # at the very end, since a crash can happen at any round.
        accountant_states = {name: get_accountant_state(client) for name, client in dp_clients.items()}
        torch.save({"round": rnd, "global_state": global_state, "history": history,
                    "accountant_states": accountant_states}, resume_path)

    total_elapsed = time.time() - t_start
    eps_label = epsilon if epsilon is not None else "inf"
    print(f"=== RQ3 epsilon={eps_label} complete in {total_elapsed/60:.1f} min ===")

    final_eps = None
    for client in dp_clients.values():
        if client["engine"] is not None:
            final_eps = client["engine"].get_epsilon(TARGET_DELTA)
            break
    torch.save({"epsilon_target": epsilon, "epsilon_real_final": final_eps, "rounds": ROUNDS,
                "global_state": global_state, "final_eval": history[-1]["eval"] if history else None},
               os.path.join(CKPT_DIR, f"fl_{tag}_final.pth"))
    print(f"Saved checkpoint: fl_{tag}_final.pth (real final epsilon: {final_eps})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epsilon", type=str, required=True, help="1, 3, 8, or inf")
    args = ap.parse_args()
    eps = None if args.epsilon.lower() == "inf" else float(args.epsilon)
    run(eps)
