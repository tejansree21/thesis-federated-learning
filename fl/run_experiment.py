"""
Phase 2 driver -- real multi-round FL over the 8 real institutional clients
built in Phase 1, for the Phase 0b winning architecture (BiomedCLIP v5's
same BiomedCLIPBrainClassifier). Sequential, in-process orchestration (see
scaffold.py / local_train.py docstrings for why: Ray can't start on this
Windows setup, and the GPU is single-tenant anyway so nothing would run
concurrently under Flower's simulation either). Real train -> aggregate ->
broadcast -> repeat, same requirement the original Flower-based decision
was chosen to satisfy -- just without the Flower package itself.

Global model starts from the SAME pretrained-BiomedCLIP initialization v2
onward all used (fresh backbone + fresh head), not from v5's own already
fine-tuned weights -- starting from v5_best would leak centralized-trained
information into a result meant to be compared against centralized
training, invalidating RQ1's Δ_acc(k) = AUC(f_fed) - AUC(f_cent).

Usage: python run_experiment.py --mechanism {fedavg,fedprox,scaffold,fedper}
                                  [--rounds 15] [--local_epochs 1]
                                  [--proximal_mu 0.01]   # fedprox only
"""
import argparse
import copy
import json
import os
import time

import torch

from data import BrainMRIDataset, CLIENT_NAMES, PREPROCESS_TRAIN, PREPROCESS_VAL, load_client_split, load_shared_test_set
from local_train import evaluate, local_train
from model import CLASSES, clone_state, is_backbone_key, load_state, new_model, zeros_like_state
from scaffold import local_train_scaffold
from scaffold import LR as SCAFFOLD_LR
from local_train import LR as DEFAULT_LR

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")
HISTORY_DIR = os.path.join(HERE, "history")


def weighted_average(states_and_weights, keys=None):
    total_w = sum(w for _, w in states_and_weights)
    keys = keys or list(states_and_weights[0][0].keys())
    out = {}
    for k in keys:
        out[k] = sum(s[k] * w for s, w in states_and_weights) / total_w
    return out


def load_all_clients():
    clients = {}
    for name in CLIENT_NAMES:
        tr_rows, va_rows = load_client_split(name)
        clients[name] = {
            "train_ds": BrainMRIDataset(tr_rows, PREPROCESS_TRAIN),
            "val_ds": BrainMRIDataset(va_rows, PREPROCESS_VAL) if va_rows else None,
        }
    return clients


def run(mechanism, rounds, local_epochs, proximal_mu, lr, tag=None):
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(HISTORY_DIR, exist_ok=True)
    tag = tag or mechanism

    print(f"=== FL experiment: {mechanism} | rounds={rounds} local_epochs={local_epochs} "
          f"proximal_mu={proximal_mu} lr={lr} ===")

    model = new_model()
    global_state = clone_state(model)
    shared_test_ds = BrainMRIDataset(load_shared_test_set(), PREPROCESS_VAL)
    clients = load_all_clients()
    for name, c in clients.items():
        print(f"  client {name}: train={len(c['train_ds'])} val={len(c['val_ds']) if c['val_ds'] else 0}")

    # SCAFFOLD state
    c_global = zeros_like_state(model)
    client_controls = {name: zeros_like_state(model) for name in CLIENT_NAMES}

    # FedPer state: per-client personalized head, keyed by state_dict key
    backbone_keys = [k for k in global_state if is_backbone_key(k)]
    head_keys = [k for k in global_state if not is_backbone_key(k)]
    client_heads = {name: {k: global_state[k].clone() for k in head_keys} for name in CLIENT_NAMES}

    history = []
    start_round = 1

    # Resume support: a multi-hour unattended run with no mid-run save would
    # repeat Phase 0b's ConvNeXt failure mode (died silently mid-epoch, lost
    # everything since the last full-epoch checkpoint). Here every single
    # round is checkpointed, not just every N.
    resume_path = os.path.join(CKPT_DIR, f"{tag}_resume.pth")
    if os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        global_state = ckpt["global_state"]
        c_global = ckpt["c_global"]
        client_controls = ckpt["client_controls"]
        client_heads = ckpt["client_heads"]
        history = ckpt["history"]
        start_round = ckpt["round"] + 1
        print(f"Resuming {tag} from round {start_round} (found {resume_path})")
        if start_round > rounds:
            print(f"Already completed {ckpt['round']}/{rounds} rounds -- nothing to do.")
            return

    t_start = time.time()

    for rnd in range(start_round, rounds + 1):
        t_round = time.time()
        round_updates = []  # (state_or_delta, n_examples) for aggregation
        fit_metrics = []

        for name in CLIENT_NAMES:
            train_ds = clients[name]["train_ds"]
            if len(train_ds) == 0:
                continue
            t_client = time.time()

            if mechanism in ("fedavg", "fedprox"):
                load_state(model, global_state)
                mu = proximal_mu if mechanism == "fedprox" else 0.0
                state, n, metrics = local_train(model, train_ds, local_epochs=local_epochs, lr=lr, proximal_mu=mu)
                round_updates.append((state, n))

            elif mechanism == "scaffold":
                load_state(model, global_state)
                y_state, new_c_local, n, n_steps, metrics = local_train_scaffold(
                    model, train_ds, c_global, client_controls[name], local_epochs=local_epochs, lr=lr)
                delta_y = {k: y_state[k] - global_state[k] for k in global_state}
                delta_c = {k: new_c_local[k] - client_controls[name][k] for k in global_state}
                client_controls[name] = new_c_local
                round_updates.append(({"delta_y": delta_y, "delta_c": delta_c}, n))

            elif mechanism == "fedper":
                local_state = {**{k: global_state[k] for k in backbone_keys}, **client_heads[name]}
                load_state(model, local_state)
                state, n, metrics = local_train(model, train_ds, local_epochs=local_epochs, lr=lr, proximal_mu=0.0)
                client_heads[name] = {k: state[k] for k in head_keys}  # head stays local, never aggregated
                round_updates.append(({k: state[k] for k in backbone_keys}, n))

            else:
                raise ValueError(f"unknown mechanism: {mechanism}")

            fit_metrics.append({"client": name, **metrics})
            print(f"    [{name}] n={n} loss={metrics['train_loss']:.4f} ({time.time()-t_client:.1f}s)", flush=True)

        # --- aggregate ---
        if mechanism in ("fedavg", "fedprox"):
            global_state = weighted_average(round_updates)

        elif mechanism == "scaffold":
            n_sampled = len(round_updates)
            avg_delta_y = {k: sum(u[0]["delta_y"][k] for u in round_updates) / n_sampled for k in global_state}
            avg_delta_c = {k: sum(u[0]["delta_c"][k] for u in round_updates) / n_sampled for k in global_state}
            global_state = {k: global_state[k] + avg_delta_y[k] for k in global_state}
            frac = n_sampled / len(CLIENT_NAMES)
            c_global = {k: c_global[k] + frac * avg_delta_c[k] for k in global_state}

        elif mechanism == "fedper":
            new_backbone = weighted_average(round_updates, keys=backbone_keys)
            global_state = {**global_state, **new_backbone}  # head slots in global_state stay as placeholders, unused

        # --- centralized round evaluation ---
        if mechanism == "fedper":
            # population metric: average of each client's OWN personalized (backbone+own head) accuracy
            # on the shared test set -- the standard way personalization methods get evaluated (no single
            # "global" head exists by design).
            accs = []
            for name in CLIENT_NAMES:
                load_state(model, {**global_state, **client_heads[name]})
                res = evaluate(model, shared_test_ds)
                accs.append(res["accuracy"])
            round_eval = {"loss": None, "accuracy": sum(accs) / len(accs), "n": len(shared_test_ds),
                          "per_client_accuracy": dict(zip(CLIENT_NAMES, accs))}
        else:
            load_state(model, global_state)
            round_eval = evaluate(model, shared_test_ds)

        elapsed = time.time() - t_round
        print(f"  Round {rnd:3d}/{rounds} | shared-test acc={round_eval['accuracy']:.4f} | {elapsed:.1f}s")
        history.append({"round": rnd, "eval": round_eval, "fit_metrics": fit_metrics, "elapsed_sec": elapsed})

        with open(os.path.join(HISTORY_DIR, f"{tag}_history.json"), "w") as f:
            json.dump(history, f, indent=2)

        torch.save({"round": rnd, "global_state": global_state, "c_global": c_global,
                    "client_controls": client_controls, "client_heads": client_heads,
                    "history": history}, resume_path)

    total_elapsed = time.time() - t_start
    print(f"=== {mechanism} complete in {total_elapsed/60:.1f} min ===")

    ckpt = {"mechanism": mechanism, "rounds": rounds, "global_state": global_state,
            "final_eval": history[-1]["eval"] if history else None}
    if mechanism == "fedper":
        ckpt["client_heads"] = client_heads
    torch.save(ckpt, os.path.join(CKPT_DIR, f"fl_{tag}_final.pth"))
    print(f"Saved checkpoint: fl_{tag}_final.pth")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mechanism", required=True, choices=["fedavg", "fedprox", "scaffold", "fedper"])
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--proximal_mu", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=None,
                     help="Defaults to 1e-5 (AdamW) for fedavg/fedprox/fedper, or 1e-3 (SGD) for "
                          "scaffold -- see scaffold.py's docstring for why these can't share one lr.")
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()
    lr = args.lr if args.lr is not None else (SCAFFOLD_LR if args.mechanism == "scaffold" else DEFAULT_LR)
    run(args.mechanism, args.rounds, args.local_epochs, args.proximal_mu, lr, args.tag)
