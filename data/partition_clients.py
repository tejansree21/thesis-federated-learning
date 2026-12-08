"""
Phase 1 -- real federated client partition for the winning architecture
(BiomedCLIP v5).

Supersedes the original Sep-17 plan of "Kaggle (2 sub-clients) + Cheng" as
the only real FL clients. That plan predates the full accounting of what
v5's actual training pool contains: 9 real sources across 3 manifests
(manifest_train_2d.csv, manifest_train_from3d.csv,
manifest_train_notumor_from3d.csv in `ra exp 2`), not just Kaggle+Cheng.
Decision (2026-09-20, explicit): partition ALL real available sources into
clients, mirroring what the centralized baseline actually saw, so RQ1's
Δ_acc(k) = AUC(f_fed) - AUC(f_cent) compares federated training against the
same real data the centralized model was trained on -- not a smaller subset
of it.

8 real clients (br35h folded into sartaj -- it has no institutional
identity of its own beyond "another public Kaggle set", and merging it
fixes sartaj's real notumor deficiency (395 -> 1,895) rather than adding a
9th degenerate single-purpose silo):

  kaggle_nickparvar     5,600 imgs   4 classes, balanced        (2D, public)
  kaggle_sartaj_br35h   4,370 imgs   4 classes, notumor-heavy   (2D, public)
  cheng_figshare        3,064 imgs   glioma/meningioma/pituitary only, no
                                     notumor at all -- real Chinese hospital
                                     gap, not a partition artifact
  utsw_glioma           5,000 imgs   glioma only                (3D-derived)
  openneuro_eu_gbm      2,525 imgs   glioma only                (3D-derived)
  upenn_gbm_train       2,403 imgs   glioma only, 307 patients  (3D-derived,
                                     verified zero overlap with the 40
                                     held-out UPenn-GBM eval_300 patients)
  remind_glioma           313 imgs   glioma only, 82 patients   (3D-derived,
                                     verified zero overlap with eval_300's
                                     21 ReMIND not_4_classes patients)
  aomic_notumor         5,824 imgs   notumor only, 728 patients (3D-derived,
                                     verified zero overlap with the 200
                                     held-out AOMIC subjects)

Real, deliberate non-IID: 5 of 8 clients see only ONE class. This is not a
synthetic partition -- it's what each real source actually contains. The
Dirichlet severity sweep (see `dirichlet_reweight_client`) is a separate,
additional ablation axis layered on top for Phase 2, not a substitute for
this real structure.

Leakage: every cross-check against the fixed eval_300 set and the existing
held-out ID lists was run before this script was written (see
CHECKLIST.md's Phase 1 entry) -- zero patient overlap confirmed for UPenn-
GBM, ReMIND, and AOMIC. This script itself does not re-derive train/val
splits within a client; that stays Phase 2's job (per-round local training),
done with the same patient-grouped split discipline used everywhere else in
this project.
"""
import os
import csv
import json
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RA_EXP_2 = r"C:\Users\tejan\OneDrive\Desktop\drive\ra exp 2"
OUT_DIR = os.path.join(HERE, "clients")

# (manifest filename, source names -> client name)
SOURCE_TO_CLIENT = {
    "nickparvar": "kaggle_nickparvar",
    "sartaj": "kaggle_sartaj_br35h",
    "br35h": "kaggle_sartaj_br35h",
    "cheng_figshare": "cheng_figshare",
    "utsw_glioma": "utsw_glioma",
    "openneuro_eu_gbm": "openneuro_eu_gbm",
    "upenn_gbm_train": "upenn_gbm_train",
    "remind": "remind_glioma",
    "aomic_id1000": "aomic_notumor",
}

MANIFESTS = ["manifest_train_2d.csv", "manifest_train_from3d.csv", "manifest_train_notumor_from3d.csv"]


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_partition():
    all_rows = []
    for fname in MANIFESTS:
        all_rows.extend(load_csv(os.path.join(RA_EXP_2, fname)))

    clients = defaultdict(list)
    unmapped = Counter()
    for r in all_rows:
        client = SOURCE_TO_CLIENT.get(r["source"])
        if client is None:
            unmapped[r["source"]] += 1
            continue
        clients[client].append(r)

    if unmapped:
        raise RuntimeError(f"Unmapped real sources found -- update SOURCE_TO_CLIENT: {dict(unmapped)}")

    return clients


def write_partition(clients):
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {}
    for name, rows in clients.items():
        out_path = os.path.join(OUT_DIR, f"{name}.csv")
        fieldnames = ["path", "class", "source", "format", "split", "patient_id"]
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fieldnames})

        class_counts = Counter(r["class"] for r in rows)
        pids = set(r["patient_id"] for r in rows if r["patient_id"].strip())
        summary[name] = {
            "n_images": len(rows),
            "n_patients": len(pids) if pids else None,
            "class_counts": dict(class_counts),
            "sources": sorted(set(r["source"] for r in rows)),
        }

    with open(os.path.join(OUT_DIR, "partition_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def dirichlet_reweight_client(rows, alpha, seed=42):
    """Phase 2 ablation utility, not applied here. Resamples a client's real
    rows per-class according to a Dirichlet(alpha) draw over class
    proportions -- lower alpha = more severe synthetic label-skew layered on
    top of the real partition above, matching the checklist's "tunable
    non-IID severity sweep on top of the real client split" plan. Sampling
    is with replacement within each class's own real rows only -- never
    fabricates a row belonging to a class the client doesn't actually have
    (a client with zero real notumor stays at zero, regardless of alpha)."""
    import numpy as np
    rng = np.random.RandomState(seed)
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["class"]].append(r)
    classes = sorted(by_class)
    if len(classes) <= 1:
        return list(rows)  # nothing to reweight on a single-class client
    props = rng.dirichlet([alpha] * len(classes))
    n = len(rows)
    out = []
    for cls, p in zip(classes, props):
        k = int(round(p * n))
        pool = by_class[cls]
        if not pool:
            continue
        idx = rng.randint(0, len(pool), size=k)
        out.extend(pool[i] for i in idx)
    return out


def main():
    clients = build_partition()
    summary = write_partition(clients)

    print(f"Real federated client partition -- {len(clients)} clients, "
          f"{sum(s['n_images'] for s in summary.values()):,} total images\n")
    for name, s in sorted(summary.items()):
        pid_str = f", {s['n_patients']} patients" if s["n_patients"] else ""
        print(f"  {name:22s} {s['n_images']:6,} imgs{pid_str}")
        print(f"    classes: {s['class_counts']}")
        print(f"    real sources merged in: {s['sources']}")
    print(f"\nWritten to {OUT_DIR}/<client>.csv + partition_summary.json")


if __name__ == "__main__":
    main()
