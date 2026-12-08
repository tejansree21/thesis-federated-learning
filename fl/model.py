"""
Federation-facing wrapper around the winning Phase 0b architecture
(BiomedCLIP v5, `BiomedCLIPBrainClassifier` in RA-Experiments/brain_biomedclip
/smoke_test.py). Reused as-is, not reimplemented -- the FL harness needs to
produce a model comparable to the real centralized baseline for RQ1, so
using a second, hand-copied definition would risk a silent architecture
drift between the two numbers being compared.
"""
import os
import sys

import numpy as np
import torch

BRAIN_DIR = r"C:\Users\tejan\OneDrive\Desktop\drive\RA-Experiments\brain_biomedclip"
sys.path.insert(0, BRAIN_DIR)
from smoke_test import BiomedCLIPBrainClassifier, N_CLASSES, IMG_SIZE  # noqa: E402

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def new_model() -> BiomedCLIPBrainClassifier:
    return BiomedCLIPBrainClassifier().to(DEVICE)


def clone_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}


def load_state(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    model.load_state_dict({k: v.to(DEVICE) for k, v in state.items()}, strict=True)


def zeros_like_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: torch.zeros_like(v, device="cpu") for k, v in model.state_dict().items()}


def is_backbone_key(key: str) -> bool:
    return key.startswith("visual.")


def get_params(model: torch.nn.Module) -> list[np.ndarray]:
    return [v.detach().cpu().numpy() for v in model.state_dict().values()]


def set_params(model: torch.nn.Module, params: list[np.ndarray]) -> None:
    keys = list(model.state_dict().keys())
    state = {k: torch.tensor(v) for k, v in zip(keys, params)}
    model.load_state_dict(state, strict=True)
