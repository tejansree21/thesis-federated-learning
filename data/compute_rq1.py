"""
Phase 6 / RQ1 -- real Δ_acc(k) = AUC(f_fed) - AUC(f_cent) on eval_300,
from the per-sample probability files score_300_*.py already produced.

AUC = macro one-vs-rest ROC-AUC over the 4 named classes only
(glioma/meningioma/notumor/pituitary, 270/300 real samples) -- real
scoping decision (see CHECKLIST.md's "Phase 6" section): not_4_classes
has no probability column to score against under standard multi-class
AUC, so it's kept as its own already-familiar real accuracy metric
instead of folded into AUC.

FedPer has no single global head (8 real personalized per-client heads).
Per the same scoping section: scored once per client head, then the 8
real per-client AUCs are averaged into one number -- matching Phase 2's
own round-eval convention of averaging per-client accuracy on the shared
test set.

SCAFFOLD's real checkpoint is 100% NaN (confirmed directly, not assumed --
see CHECKLIST.md): every real prediction is recorded as pred=None in its
score_300_fl_scaffold.json. AUC is reported as real "N/A" for it, not a
fabricated ~0.5 -- there are zero real usable predictions to compute an
AUC from.
"""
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

MODELS = {
    "centralized_v5": "score_300_biomedclip_v5.json",
    "fedavg": "score_300_fl_fedavg.json",
    "fedprox": "score_300_fl_fedprox.json",
    "scaffold": "score_300_fl_scaffold.json",
    "adaptive": "score_300_fl_adaptive.json",
    "confound": "score_300_fl_confound.json",
}


def load_results(path):
    with open(os.path.join(HERE, path)) as f:
        return json.load(f)


def compute_auc(results):
    """Macro one-vs-rest ROC-AUC over the 4 named classes, using only real
    rows with a truth in CLASSES and a real (non-None) probability vector.
    Returns (auc, n_used, n_total_4class) -- auc is None if there are zero
    real usable rows (e.g. a fully-diverged checkpoint)."""
    rows = [r for r in results if r["truth"] in CLASS_IDX]
    n_total_4class = len(rows)
    usable = [r for r in rows if r["probs"] is not None]
    n_used = len(usable)
    if n_used == 0:
        return None, n_used, n_total_4class
    y_true = np.array([CLASS_IDX[r["truth"]] for r in usable])
    y_score = np.array([r["probs"] for r in usable])
    # real guard: roc_auc_score needs every class represented to compute a
    # real one-vs-rest curve per class -- true here since eval_300's 4
    # named classes each have real samples, but stated explicitly rather
    # than silently trusting it.
    if len(set(y_true.tolist())) < len(CLASSES):
        return None, n_used, n_total_4class
    auc = roc_auc_score(y_true, y_score, multi_class="ovr", average="macro")
    return float(auc), n_used, n_total_4class


def not_4_classes_accuracy(results):
    rows = [r for r in results if r["truth"] == "not_4_classes"]
    if not rows:
        return None, 0
    correct = sum(1 for r in rows if r["correct"])
    return correct / len(rows), len(rows)


def main():
    summary = {}

    for name, path in MODELS.items():
        results = load_results(path)
        auc, n_used, n_total = compute_auc(results)
        n4_acc, n4_total = not_4_classes_accuracy(results)
        summary[name] = {"auc": auc, "n_used": n_used, "n_total_4class": n_total,
                          "not_4_classes_acc": n4_acc, "not_4_classes_n": n4_total}

    fedper_client_aucs = {}
    for client in FEDPER_CLIENTS:
        path = f"score_300_fl_fedper_{client}.json"
        full_path = os.path.join(HERE, path)
        if not os.path.exists(full_path):
            print(f"  WARNING: {path} not found -- FedPer average will be incomplete")
            continue
        results = load_results(path)
        auc, n_used, n_total = compute_auc(results)
        fedper_client_aucs[client] = auc

    valid_fedper_aucs = [a for a in fedper_client_aucs.values() if a is not None]
    fedper_auc = float(np.mean(valid_fedper_aucs)) if valid_fedper_aucs else None
    summary["fedper"] = {
        "auc": fedper_auc,
        "per_client_auc": fedper_client_aucs,
        "n_clients_used": len(valid_fedper_aucs),
    }

    cent_auc = summary["centralized_v5"]["auc"]
    print("=== Real RQ1 result: Delta_acc(k) = AUC(f_fed) - AUC(f_cent) ===\n")
    print(f"Centralized (v5) real AUC: {cent_auc:.4f}\n")
    print(f"{'Mechanism':<14} {'Real AUC':>10} {'Delta_acc':>12}")
    for name in ["fedavg", "fedprox", "scaffold", "fedper", "adaptive", "confound"]:
        auc = summary[name]["auc"]
        if auc is None:
            print(f"{name:<14} {'N/A':>10} {'N/A':>12}   (no real usable predictions)")
        else:
            delta = auc - cent_auc
            print(f"{name:<14} {auc:>10.4f} {delta:>+12.4f}")

    print("\nReal not_4_classes accuracy (reported separately, not in AUC):")
    for name in ["centralized_v5", "fedavg", "fedprox", "scaffold", "adaptive", "confound"]:
        acc = summary[name]["not_4_classes_acc"]
        print(f"  {name:<14} {acc*100:.1f}%" if acc is not None else f"  {name:<14} n/a")

    out_path = os.path.join(HERE, "rq1_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
