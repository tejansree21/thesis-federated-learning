"""
Data loading for the FL harness: per-client local datasets (the real 8-way
partition from `data/partition_clients.py`) plus the shared, already-
established real held-out 2D test set (`ra exp 2/manifest_test_2d.csv`,
n=1,994 -- the same set every Phase 0b architecture reported its
"Real held-out Test evaluation" against) used ONLY for round-by-round
centralized convergence tracking. eval_300 is never touched here -- it
stays reserved for the final RQ1 Δ_acc(k) comparison, not per-round
decisions.
"""
import csv
import os

import numpy as np
import open_clip
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

RA_EXP_2 = r"C:\Users\tejan\OneDrive\Desktop\drive\ra exp 2"
CLIENTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "clients")
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

_, PREPROCESS_TRAIN, PREPROCESS_VAL = open_clip.create_model_and_transforms(
    "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
)

CLIENT_NAMES = [
    "kaggle_nickparvar", "kaggle_sartaj_br35h", "cheng_figshare", "utsw_glioma",
    "openneuro_eu_gbm", "upenn_gbm_train", "remind_glioma", "aomic_notumor",
]


def _load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class BrainMRIDataset(Dataset):
    def __init__(self, rows, transform, base_dir=RA_EXP_2):
        self.rows = rows
        self.transform = transform
        self.base_dir = base_dir

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = Image.open(os.path.join(self.base_dir, r["path"])).convert("RGB")
        return self.transform(img), CLASS_TO_IDX[r["class"]]


def load_client_split(client_name: str, val_frac: float = 0.15, seed: int = 42):
    """Patient-grouped split when patient_id is real and populated (the 6
    real 3D-derived / Cheng clients); a plain row-level split for the 2
    Kaggle clients, which carry no real patient identity to group on (each
    row is an independent anonymized 2D image)."""
    rows = _load_csv(os.path.join(CLIENTS_DIR, f"{client_name}.csv"))
    pids = [r["patient_id"].strip() for r in rows]
    if all(pids) and len(set(pids)) > 1:
        groups = np.array(pids)
        gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
        tr_idx, va_idx = next(gss.split(np.arange(len(rows)), groups=groups))
        tr = [rows[i] for i in tr_idx]
        va = [rows[i] for i in va_idx]
        assert not (set(pids[i] for i in tr_idx) & set(pids[i] for i in va_idx)), "patient leakage"
    else:
        rng = np.random.RandomState(seed)
        idx = rng.permutation(len(rows))
        n_val = int(len(rows) * val_frac)
        va = [rows[i] for i in idx[:n_val]]
        tr = [rows[i] for i in idx[n_val:]]
    return tr, va


def load_shared_test_set():
    """The real, established held-out 2D test set (n=1,994) used for
    round-by-round centralized evaluation only. Never used for eval_300's
    final RQ1 comparison."""
    return _load_csv(os.path.join(RA_EXP_2, "manifest_test_2d.csv"))
