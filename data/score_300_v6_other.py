"""
Scores the 5-class model (glioma/meningioma/notumor/pituitary/other) against
the real 300-scan eval set. Different scoring rule than the 4-class models:
"other" is now a real predicted class, so not_4_classes is scored by
argmax == "other", not a confidence threshold.
"""
import os
import sys
import glob
import json

import numpy as np
import cv2
import torch
from PIL import Image
import open_clip

BRAIN_DIR = r"C:\Users\tejan\OneDrive\Desktop\drive\RA-Experiments\brain_biomedclip"
sys.path.insert(0, BRAIN_DIR)
import validate_upenn_external as V
from smoke_test import IMG_SIZE

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(HERE, "eval_300")
MANIFEST_PATH = os.path.join(HERE, "eval_300_manifest.json")
CKPT_PATH = os.path.join(BRAIN_DIR, "checkpoints", "brain_biomedclip_v6_other_best.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["glioma", "meningioma", "notumor", "pituitary", "other"]


class FiveClassModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        clip_model, _, _ = open_clip.create_model_and_transforms(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        )
        self.visual = clip_model.visual
        del clip_model
        with torch.no_grad():
            dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
            feat_dim = self.visual(dummy).shape[-1]
        self.head = torch.nn.Linear(feat_dim, len(CLASSES))

    def forward(self, x):
        return self.head(self.visual(x))


def load_dicom_volume(patient_dir):
    dcm_files = sorted(glob.glob(os.path.join(patient_dir, "*.dcm")))
    file_bytes_list = [open(f, "rb").read() for f in dcm_files]
    nifti_bytes = V._assemble_dicom_series(file_bytes_list)
    vol_hu, _ = V._decode_medical_volume(nifti_bytes)
    return vol_hu


def load_nifti_volume(patient_dir):
    patterns = ["*.nii.gz", "*T1w*.nii.gz", "*-t1c.nii.gz", "*-t1n.nii.gz", "anat/*T1w*.nii.gz"]
    for pat in patterns:
        matches = sorted(glob.glob(os.path.join(patient_dir, pat)))
        matches = [m for m in matches if "seg" not in os.path.basename(m).lower()]
        if matches:
            with open(matches[0], "rb") as f:
                vol_hu, _ = V._decode_medical_volume(f.read())
            return vol_hu
    raise ValueError(f"No NIfTI sequence found in {patient_dir}")


def predict_probs(model, preprocess_val, img_rgb_uint8):
    x = preprocess_val(Image.fromarray(img_rgb_uint8)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)[0].cpu().numpy()
    return V.softmax(logits)


def score_volume(model, preprocess_val, vol_hu):
    z = vol_hu.shape[0]
    n_candidates = min(V.BRAIN_SLICE_SCAN_MAX, z)
    indices = sorted(set(int(i) for i in np.linspace(0, z - 1, n_candidates)))
    grays = {zi: V._window_to_uint8(vol_hu[zi]) for zi in indices}
    tissue = {zi: float((g > V.BRAIN_TISSUE_FLOOR).mean()) for zi, g in grays.items()}
    peak = max(tissue.values()) if tissue else 0.0
    kept = indices
    if peak > 0:
        k = [zi for zi in indices if tissue[zi] >= 0.85 * peak]
        if k:
            kept = k

    # Majority vote across all kept candidate slices, not a single "best" slice.
    # The old rule (rank by 1-P(notumor)) was fine for 4-class scoring but
    # structurally biased against ever picking a slice classified "other":
    # a glioma-like slice also scores high on "not notumor", so it could win
    # even in a genuine not_4_classes volume, starving "other" of a chance
    # to ever be the reported prediction.
    all_probs = []
    for zi in kept:
        rgb = cv2.cvtColor(grays[zi], cv2.COLOR_GRAY2RGB)
        cropped = V._crop_head_roi(rgb)
        probs = predict_probs(model, preprocess_val, cropped)
        all_probs.append(probs)

    if not all_probs:
        return None

    votes = [int(np.argmax(p)) for p in all_probs]
    winner = max(set(votes), key=votes.count)
    winning_probs = [p for p, v in zip(all_probs, votes) if v == winner]
    return np.mean(winning_probs, axis=0)


def main():
    if not os.path.exists(CKPT_PATH):
        print(f"No v6_other checkpoint found at {CKPT_PATH} -- nothing to score.")
        return

    model = FiveClassModel().to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded v6_other: epoch {ckpt['epoch']}, best_acc={ckpt['best_acc']:.4f}")

    _, _, preprocess_val = open_clip.create_model_and_transforms(
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
    )

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    print(f"Scoring {len(manifest)} scans...\n")

    results = []
    correct, total = 0, 0
    by_class_correct, by_class_total = {}, {}

    for i, entry in enumerate(manifest):
        path = os.path.join(HERE, entry["path"])
        try:
            if entry["format"] == "2d":
                img_rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
                cropped = V._crop_head_roi(img_rgb)
                probs = predict_probs(model, preprocess_val, cropped)
            elif entry["format"] == "3d_dicom":
                probs = score_volume(model, preprocess_val, load_dicom_volume(path))
            elif entry["format"] == "3d_nifti":
                probs = score_volume(model, preprocess_val, load_nifti_volume(path))
        except Exception as e:
            print(f"  [{i+1}/{len(manifest)}] {entry['id']}: FAILED -- {e}")
            continue

        truth = entry["truth"]
        pred_class = CLASSES[int(np.argmax(probs))]
        expected = "other" if truth == "not_4_classes" else truth
        is_correct = pred_class == expected

        results.append({"id": entry["id"], "truth": truth, "pred": pred_class, "correct": is_correct})
        correct += is_correct
        total += 1
        by_class_correct[truth] = by_class_correct.get(truth, 0) + is_correct
        by_class_total[truth] = by_class_total.get(truth, 0) + 1

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(manifest)}] running acc: {correct}/{total} = {correct/total*100:.1f}%", flush=True)

    print(f"\n  Per-class (v6, real 5-way with trained 'other' class):")
    for cls in ["glioma", "meningioma", "notumor", "pituitary", "not_4_classes"]:
        if cls in by_class_total:
            c, t = by_class_correct[cls], by_class_total[cls]
            print(f"    {cls:15s} {c}/{t} = {c/t*100:.1f}%")
    print(f"  OVERALL: {correct}/{total} = {correct/total*100:.1f}%\n")

    with open(os.path.join(HERE, "score_300_v6_other.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
