"""
Multi-seed extension of compute_rq1.py -- addresses the one disclosed limitation left in the
thesis draft (NOTES.md: "every result comes from a single run, 3-5 seeds is the cheapest
credibility gain still available"). Written 2026-10-09 while fl/seed_variance_orchestrate.sh
runs its 12 real reruns (6 mechanisms x 2 extra seeds) -- this script is ready to run the moment
each seed's checkpoint has been scored (score_300_fl.py --seed-tag seed2/seed3, a separate,
real GPU step not yet run as of writing: the GPU is fully committed to training the 12 reruns
first, see fl/checkpoints/ for what currently exists).

Does NOT replace compute_rq1.py -- that stays as the real, final seed-1 record. This script
reports mean +/- std across however many seeds (1, 2, or 3) are actually found for each
mechanism, so it degrades honestly rather than failing if seed2/seed3 scoring hasn't happened
yet for some mechanism.
"""
import glob
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}

FEDPER_CLIENTS = [
    "kaggle_nickparvar", "kaggle_sartaj_br35h", "cheng_figshare", "utsw_glioma",
    "openneuro_eu_gbm", "upenn_gbm_train", "remind_glioma", "aomic_notumor",
]

MECHANISMS = ["fedavg", "fedprox", "scaffold", "fedper", "adaptive", "confound"]
SEED_TAGS = [None, "seed2", "seed3"]  # None = the original seed-1 run


def load_results(path):
    with open(path) as f:
        return json.load(f)


def compute_auc(results):
    """Same real scoring rule as compute_rq1.py -- macro one-vs-rest ROC-AUC over the 4 named
    classes, real rows only. Returns None if zero usable rows (e.g. a diverged checkpoint)."""
    rows = [r for r in results if r["truth"] in CLASS_IDX]
    usable = [r for r in rows if r["probs"] is not None]
    if not usable:
        return None
    y_true = np.array([CLASS_IDX[r["truth"]] for r in usable])
    y_score = np.array([r["probs"] for r in usable])
    if len(set(y_true.tolist())) < len(CLASSES):
        return None
    return float(roc_auc_score(y_true, y_score, multi_class="ovr", average="macro"))


def score_file_path(mechanism, seed_tag):
    suffix = f"_{seed_tag}" if seed_tag else ""
    return os.path.join(HERE, f"score_300_fl_{mechanism}{suffix}.json")


def fedper_auc_for_seed(seed_tag):
    """Averages the 8 real per-client AUCs for one seed, same convention as compute_rq1.py."""
    suffix = f"_{seed_tag}" if seed_tag else ""
    client_aucs = []
    for client in FEDPER_CLIENTS:
        path = os.path.join(HERE, f"score_300_fl_fedper_{client}{suffix}.json")
        if not os.path.exists(path):
            return None  # incomplete for this seed -- don't average a partial set silently
        auc = compute_auc(load_results(path))
        if auc is not None:
            client_aucs.append(auc)
    return float(np.mean(client_aucs)) if client_aucs else None


def aucs_across_seeds(mechanism):
    """Returns {seed_label: auc_or_None} for every seed tag that has a scored file on disk."""
    found = {}
    for seed_tag in SEED_TAGS:
        label = seed_tag or "seed1"
        if mechanism == "fedper":
            auc = fedper_auc_for_seed(seed_tag)
            if auc is not None or glob.glob(os.path.join(
                    HERE, f"score_300_fl_fedper_*{'_' + seed_tag if seed_tag else ''}.json")):
                found[label] = auc
        else:
            path = score_file_path(mechanism, seed_tag)
            if os.path.exists(path):
                found[label] = compute_auc(load_results(path))
    return found


def main():
    cent_path = os.path.join(HERE, "score_300_biomedclip_v5.json")
    cent_auc = compute_auc(load_results(cent_path)) if os.path.exists(cent_path) else None

    summary = {"centralized_v5": {"auc": cent_auc, "n_seeds": 1 if cent_auc is not None else 0}}
    print("=== RQ1 multi-seed result: mean +/- std AUC per mechanism ===\n")
    if cent_auc is not None:
        print(f"Centralized (v5), single run (not federated, not re-seeded): AUC {cent_auc:.4f}\n")

    header = f"{'Mechanism':<12} {'n_seeds':>8} {'mean AUC':>10} {'std':>8}  per-seed"
    print(header)
    for mech in MECHANISMS:
        seed_aucs = aucs_across_seeds(mech)
        valid = [a for a in seed_aucs.values() if a is not None]
        n_seeds = len(seed_aucs)
        n_valid = len(valid)
        mean_auc = float(np.mean(valid)) if valid else None
        std_auc = float(np.std(valid)) if len(valid) > 1 else (0.0 if len(valid) == 1 else None)
        summary[mech] = {
            "n_seeds_found": n_seeds, "n_seeds_valid": n_valid,
            "mean_auc": mean_auc, "std_auc": std_auc,
            "per_seed_auc": seed_aucs,
        }
        per_seed_str = ", ".join(f"{k}={v:.4f}" if v is not None else f"{k}=N/A"
                                  for k, v in seed_aucs.items())
        if mean_auc is None:
            print(f"{mech:<12} {n_seeds:>8} {'N/A':>10} {'N/A':>8}  {per_seed_str or '(none scored yet)'}")
        else:
            std_str = f"{std_auc:.4f}" if n_valid > 1 else "n/a (1 seed)"
            print(f"{mech:<12} {n_seeds:>8} {mean_auc:>10.4f} {std_str:>8}  {per_seed_str}")

    print("\nNote: n_seeds reflects how many *scored* files exist right now, not how many "
          "training runs exist. Scoring a new seed's checkpoint (score_300_fl.py --seed-tag "
          "seedN) is itself a GPU step -- run it only once the training GPU is free, since "
          "the training chain currently has priority.")

    out_path = os.path.join(HERE, "rq1_results_multiseed.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
