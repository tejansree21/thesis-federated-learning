"""
RQ2 -- explainability fidelity. IoU(x) = |S(x) intersect R(x)| / |S(x) union
R(x)|, S(x) via occlusion-sensitivity saliency, R(x) a real expert-
annotated tumor segmentation mask. Compares the centralized winner
(BiomedCLIP v5) against the federated winner (FedProx) on identical real
cases.

Real scoping finding (2026-09-21, see CHECKLIST.md): the only real
segmentation masks available on this disk are BraTS-Africa's 51
"OtherNeoplasms" patients -- real non-glioma lesions that were deliberately
EXCLUDED from the 4-class training/eval pools (see ra exp 2's own
NORMALIZATION_README.md). The 95-patient confirmed-glioma BraTS-Africa
subfolder exists but is empty on this machine; UPenn-GBM's real masks
aren't present at all.

This means the experiment actually run here is a real, honest variant of
RQ2, not literally "does glioma-classification saliency match glioma
ground truth": for real cases the model cannot correctly classify into any
of its 4 known classes, does its visual attention (via occlusion
sensitivity, keyed to whatever class it happens to predict) still
correctly localize to the real lesion, or is it attending to irrelevant
anatomy? A real, meaningful question about whether the model "looks in the
right place" even in its own documented blind spot -- not the original
literal framing, and described as such rather than mislabeled.
"""
import glob
import json
import os
import sys

import cv2
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

BRAIN_DIR = r"C:\Users\tejan\OneDrive\Desktop\drive\RA-Experiments\brain_biomedclip"
sys.path.insert(0, BRAIN_DIR)
import validate_upenn_external as V  # noqa: E402
from smoke_test import BiomedCLIPBrainClassifier  # noqa: E402

FL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FL_DIR)
from data import PREPROCESS_VAL  # noqa: E402

BRATS_DIR = r"C:\Users\tejan\Downloads\PKG - BraTS-Africa\BraTS-Africa\51_OtherNeoplasms"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GRID = 14           # 224 / 16 = 14x14 occlusion patches
OCC_BATCH = 32       # occluded variants per forward-pass batch
# Real fix found during the smoke test (2026-09-21): a fixed top-20% S(x)
# structurally caps IoU low whenever the real lesion is much smaller than
# 20% of the frame (486-6,263 px out of 50,176 seen here) -- even perfect
# localization can't beat |R|/|S| in that case. S(x) is now sized to match
# each real lesion's own real pixel count instead, so IoU measures location
# agreement, not a size mismatch.


def crop_head_roi_with_box(img_rgb, pad_frac=0.15, border_band_frac=0.04,
                            border_dark_thresh=40.0, min_removed_frac=0.20):
    """Same real logic as validate_upenn_external._crop_head_roi, but also
    returns the crop box (or None) so the identical crop can be applied to
    the real mask slice for pixel alignment."""
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    bh_band, bw_band = max(1, int(h * border_band_frac)), max(1, int(w * border_band_frac))
    border_pixels = np.concatenate([gray[:bh_band, :].ravel(), gray[-bh_band:, :].ravel(),
                                     gray[:, :bw_band].ravel(), gray[:, -bw_band:].ravel()])
    if border_pixels.mean() >= border_dark_thresh:
        return img_rgb, None
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels <= 1:
        return img_rgb, None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = stats[largest]
    if area < 0.15 * h * w:
        return img_rgb, None
    pad_x, pad_y = int(bw * pad_frac), int(bh * pad_frac)
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(w, x + bw + pad_x), min(h, y + bh + pad_y)
    if (x1 - x0) < 0.5 * w or (y1 - y0) < 0.5 * h:
        return img_rgb, None
    if 1.0 - ((x1 - x0) * (y1 - y0)) / (h * w) < min_removed_frac:
        return img_rgb, None
    return img_rgb[y0:y1, x0:x1], (x0, y0, x1, y1)


def load_patient_volume_and_mask(patient_dir):
    pid = os.path.basename(patient_dir)
    img_path = os.path.join(patient_dir, f"{pid}-t1c.nii.gz")
    seg_path = os.path.join(patient_dir, f"{pid}-seg.nii.gz")
    if not (os.path.exists(img_path) and os.path.exists(seg_path)):
        return None, None
    vol = nib.load(img_path).get_fdata()          # (H, W, Z) real intensities
    seg = nib.load(seg_path).get_fdata()           # (H, W, Z) real integer labels (0=background)
    vol = np.transpose(vol, (2, 0, 1))              # -> (Z, H, W), matches this project's other loaders
    seg = np.transpose(seg, (2, 0, 1))
    return vol, seg


def pick_lesion_slice(seg):
    """Real slice with the largest real segmented lesion area -- ensures
    the comparison is against a slice where the ground truth is actually
    meaningful, not an incidental near-empty one."""
    areas = seg.reshape(seg.shape[0], -1).sum(axis=1)
    zi = int(np.argmax(areas))
    return zi if areas[zi] > 0 else None


def predict_probs(model, x):
    with torch.no_grad():
        logits = model(x.to(DEVICE))[0].cpu().numpy()
    return V.softmax(logits)


def predict_logits(model, x):
    with torch.no_grad():
        return model(x.to(DEVICE))[0].cpu().numpy()


def occlusion_sensitivity(model, cropped_rgb_uint8, target_idx):
    """Real occlusion-sensitivity: slide a grid of patches, measure the
    real drop in the target class's raw logit when each patch is occluded
    (replaced with the image's own mean value). Batches the GRID*GRID
    occluded variants for real GPU throughput.

    Real fix found during the smoke test (2026-09-21): this used to measure
    the drop in post-softmax PROBABILITY, but this project's real
    predictions on these out-of-distribution BraTS-Africa cases are
    saturated at ~0.98-1.0 confidence. At that saturation, occlusion moves
    probability by only ~1e-4 to 1e-5 -- on the order of the forward pass's
    own float32 numerical noise -- so the resulting "saliency" map had no
    real spatial structure (confirmed: its hot pixels covered the entire
    224x224 frame, not a coherent region). The raw pre-softmax logit for
    the same class does not saturate and showed a real, spatially coherent
    signal (range roughly -1 to +1, not ~1e-4) on the same case, so
    occlusion is now measured in logit space."""
    img = PREPROCESS_VAL(__import__("PIL.Image", fromlist=["Image"]).fromarray(cropped_rgb_uint8))
    baseline_logit = predict_logits(model, img.unsqueeze(0))[target_idx]

    c, h, w = img.shape
    ph, pw = h // GRID, w // GRID
    mean_val = img.mean()
    variants = []
    for gy in range(GRID):
        for gx in range(GRID):
            v = img.clone()
            v[:, gy * ph:(gy + 1) * ph, gx * pw:(gx + 1) * pw] = mean_val
            variants.append(v)
    variants = torch.stack(variants)  # (GRID*GRID, C, H, W)

    drops = np.zeros(GRID * GRID, dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(variants), OCC_BATCH):
            batch = variants[i:i + OCC_BATCH].to(DEVICE)
            logits = model(batch).cpu().numpy()
            drops[i:i + OCC_BATCH] = baseline_logit - logits[:, target_idx]

    heat = drops.reshape(GRID, GRID)
    heat = np.clip(heat, 0, None)  # only positive "removing this hurt confidence" signal counts as salient
    heat_224 = cv2.resize(heat, (224, 224), interpolation=cv2.INTER_CUBIC)
    return heat_224


def compute_iou(saliency_224, mask_224):
    """S(x) is sized to match the real lesion's own pixel count (top-|R(x)|
    most-salient pixels), not a fixed fraction of the frame -- see the real
    fix note above GRID. A None return still means occlusion produced no
    real positive signal at all (saliency_224.max() <= 0), which happens
    when the model's baseline confidence is already saturated near 1.0 and
    no single patch removal can register a measurable drop -- a real,
    reportable limitation of confidence-drop saliency, not a bug in this
    function."""
    n_lesion = int(mask_224.sum())
    if n_lesion == 0 or saliency_224.max() <= 0:
        return None
    flat = saliency_224.ravel()
    top_idx = np.argpartition(flat, -n_lesion)[-n_lesion:]
    s_bin = np.zeros_like(flat, dtype=bool)
    s_bin[top_idx] = True
    s_bin = s_bin.reshape(saliency_224.shape)
    r_bin = mask_224 > 0
    inter = np.logical_and(s_bin, r_bin).sum()
    union = np.logical_or(s_bin, r_bin).sum()
    return float(inter) / float(union) if union > 0 else None


def build_model(ckpt_path, is_fl_checkpoint):
    model = BiomedCLIPBrainClassifier().to(DEVICE).eval()
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    if is_fl_checkpoint:
        state = {k: v.to(DEVICE) for k, v in ckpt["global_state"].items()}
        model.load_state_dict(state, strict=True)
    else:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model


def main(limit=None):
    centralized = build_model(os.path.join(BRAIN_DIR, "checkpoints", "brain_biomedclip_v5_best.pth"), False)
    federated = build_model(os.path.join(FL_DIR, "checkpoints", "fl_fedprox_final.pth"), True)

    patients = sorted(glob.glob(os.path.join(BRATS_DIR, "BraTS-SSA-*")))
    if limit:
        patients = patients[:limit]
    print(f"Real BraTS-Africa OtherNeoplasms patients found: {len(patients)}")

    results = []
    for i, pdir in enumerate(patients):
        pid = os.path.basename(pdir)
        vol, seg = load_patient_volume_and_mask(pdir)
        if vol is None:
            print(f"  [{i+1}/{len(patients)}] {pid}: SKIP -- missing real image/seg file")
            continue
        zi = pick_lesion_slice(seg)
        if zi is None:
            print(f"  [{i+1}/{len(patients)}] {pid}: SKIP -- no real lesion voxels in this volume")
            continue

        gray = V._window_to_uint8(vol[zi])
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        cropped, box = crop_head_roi_with_box(rgb)
        mask_slice = seg[zi]
        mask_cropped = mask_slice[box[1]:box[3], box[0]:box[2]] if box else mask_slice
        mask_224 = cv2.resize((mask_cropped > 0).astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST)

        row = {"patient": pid, "slice": int(zi), "lesion_pixels_224": int(mask_224.sum())}
        for name, model in [("centralized_v5", centralized), ("federated_fedprox", federated)]:
            img = PREPROCESS_VAL(__import__("PIL.Image", fromlist=["Image"]).fromarray(cropped))
            probs = predict_probs(model, img.unsqueeze(0))
            target = int(np.argmax(probs))
            sal = occlusion_sensitivity(model, cropped, target)
            iou = compute_iou(sal, mask_224)
            row[name] = {"pred_class": CLASSES[target], "pred_conf": float(probs[target]), "iou": iou}

        results.append(row)
        c_iou = row["centralized_v5"]["iou"]
        f_iou = row["federated_fedprox"]["iou"]
        print(f"  [{i+1}/{len(patients)}] {pid}: centralized IoU={c_iou}, federated IoU={f_iou}", flush=True)

    valid_c = [r["centralized_v5"]["iou"] for r in results if r["centralized_v5"]["iou"] is not None]
    valid_f = [r["federated_fedprox"]["iou"] for r in results if r["federated_fedprox"]["iou"] is not None]
    summary = {
        "n_patients": len(results),
        "n_valid_centralized": len(valid_c), "mean_iou_centralized": float(np.mean(valid_c)) if valid_c else None,
        "n_valid_federated": len(valid_f), "mean_iou_federated": float(np.mean(valid_f)) if valid_f else None,
    }
    print("\n=== RQ2 real result ===")
    print(json.dumps(summary, indent=2))

    out_path = os.path.join(FL_DIR, "rq2_results.json")
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "per_patient": results}, f, indent=2)
    print(f"Saved: {out_path}")
    print("=== RQ2 COMPLETE ===")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    main(limit=args.limit)
