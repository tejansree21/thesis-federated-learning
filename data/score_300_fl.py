"""
Phase 6 / RQ1 -- score a real federated checkpoint against the real
300-scan eval set, reusing score_300_torch.py's real multi-format
inference pipeline (2D + 3D NIfTI + 3D DICOM, tissue-gate slice search)
with BiomedCLIPBrainClassifier (the FL harness's own model class,
fl/model.py) in place of the other Phase 0b architectures.

Same real scoring rule as every other score_300_*.py script, locked in
2026-09-16: for glioma/meningioma/notumor/pituitary, correct = argmax
matches truth. For not_4_classes, correct = max_prob < 0.5.

FedPer special case: there is no single global head (each of the 8 real
clients keeps its own personalized head by design). Scored once per
client head (backbone from global_state + that client's own head),
producing 8 real per-sample result files -- compute_rq1.py averages the
resulting per-client AUCs, matching Phase 2's own round-eval convention
of averaging per-client accuracy on the shared test set.

Usage: python score_300_fl.py <mechanism>
  mechanism in {fedavg, fedprox, scaffold, fedper, adaptive, confound}
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image

BRAIN_DIR = r"C:\Users\tejan\OneDrive\Desktop\drive\RA-Experiments\brain_biomedclip"
sys.path.insert(0, BRAIN_DIR)
import validate_upenn_external as V  # noqa: E402
from smoke_test import BiomedCLIPBrainClassifier  # noqa: E402

FL_DIR = r"C:\Users\tejan\OneDrive\Desktop\drive\thesis-federated-learning\fl"
sys.path.insert(0, FL_DIR)
from data import PREPROCESS_VAL  # noqa: E402
from model import is_backbone_key  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(HERE, "eval_300")
MANIFEST_PATH = os.path.join(HERE, "eval_300_manifest.json")
CKPT_DIR = os.path.join(FL_DIR, "checkpoints")

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MECHANISM_CKPT = {
    "fedavg": "fl_fedavg_final.pth",
    "fedprox": "fl_fedprox_final.pth",
    "scaffold": "fl_scaffold_final.pth",
    "fedper": "fl_fedper_final.pth",
    "adaptive": "fl_phase3_adaptive_final.pth",
    "confound": "fl_phase3_confound_final.pth",
}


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


def predict_probs(model, img_rgb_uint8):
    x = PREPROCESS_VAL(Image.fromarray(img_rgb_uint8)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)[0].cpu().numpy()
    return V.softmax(logits)


def score_volume(model, vol_hu):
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

    # best_probs always ends up set to a real computed array (even if it's
    # all-NaN, e.g. a real diverged checkpoint like SCAFFOLD's) -- NaN
    # comparisons are always False, so a plain "score > best_score" never
    # updates best_probs from its initial None if every candidate is NaN,
    # which crashed downstream. Falling back to the last real probs
    # computed keeps this an honest "the model produced NaN" result
    # instead of a silent None.
    best_score, best_probs = -1.0, None
    for zi in kept:
        rgb = cv2.cvtColor(grays[zi], cv2.COLOR_GRAY2RGB)
        cropped = V._crop_head_roi(rgb)
        probs = predict_probs(model, cropped)
        score = float(1 - probs[2])
        if best_probs is None:
            best_probs = probs
        if score > best_score:
            best_score, best_probs = score, probs
    return best_probs


def build_model(state):
    model = BiomedCLIPBrainClassifier().to(DEVICE).eval()
    model.load_state_dict({k: v.to(DEVICE) for k, v in state.items()}, strict=True)
    return model


def score_manifest(model, manifest, label):
    results = []
    correct, total = 0, 0
    by_class_correct, by_class_total = {}, {}

    for i, entry in enumerate(manifest):
        path = os.path.join(HERE, entry["path"])
        try:
            if entry["format"] == "2d":
                img_rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
                cropped = V._crop_head_roi(img_rgb)
                probs = predict_probs(model, cropped)
            elif entry["format"] == "3d_dicom":
                probs = score_volume(model, load_dicom_volume(path))
            elif entry["format"] == "3d_nifti":
                probs = score_volume(model, load_nifti_volume(path))
        except Exception as e:
            print(f"  [{label}][{i+1}/{len(manifest)}] {entry['id']}: FAILED -- {e}")
            continue

        truth = entry["truth"]
        if np.isnan(probs).any():
            # Real diverged checkpoint (e.g. SCAFFOLD -- confirmed 100% NaN
            # weights): no real prediction exists, so it's recorded as
            # such rather than forced into a fabricated class/confidence.
            results.append({"id": entry["id"], "truth": truth, "pred": None,
                             "max_prob": None, "probs": None, "correct": False})
            correct += 0
            total += 1
            by_class_correct[truth] = by_class_correct.get(truth, 0)
            by_class_total[truth] = by_class_total.get(truth, 0) + 1
            continue

        pred_idx = int(np.argmax(probs))
        pred_class = CLASSES[pred_idx]
        max_prob = float(probs[pred_idx])
        is_correct = (max_prob < 0.5) if truth == "not_4_classes" else (pred_class == truth)

        results.append({"id": entry["id"], "truth": truth, "pred": pred_class,
                         "max_prob": max_prob, "probs": probs.tolist(), "correct": is_correct})
        correct += is_correct
        total += 1
        by_class_correct[truth] = by_class_correct.get(truth, 0) + is_correct
        by_class_total[truth] = by_class_total.get(truth, 0) + 1

        if (i + 1) % 50 == 0:
            print(f"  [{label}][{i+1}/{len(manifest)}] running acc: {correct}/{total} = {correct/total*100:.1f}%",
                  flush=True)

    print(f"\n  Per-class ({label}):")
    for cls in list(CLASSES) + ["not_4_classes"]:
        if cls in by_class_total:
            c, t = by_class_correct[cls], by_class_total[cls]
            print(f"    {cls:15s} {c}/{t} = {c/t*100:.1f}%")
    print(f"  OVERALL ({label}): {correct}/{total} = {correct/total*100:.1f}%\n")
    return results


def main(mechanism, limit=None, seed_tag=None):
    """seed_tag (e.g. "seed2", "seed3"): scores a seed-variance rerun's checkpoint
    (fl_{mechanism}_{seed_tag}_final.pth, see fl/seed_variance_orchestrate.sh) instead
    of the original fl_{mechanism}_final.pth, and writes output under a matching
    score_300_fl_{mechanism}_{seed_tag}.json name so compute_rq1_multiseed.py can
    find it without colliding with the original seed-1 result."""
    if seed_tag:
        # derive from the real seed-1 filename rather than assuming "fl_{mechanism}_..." --
        # adaptive/confound's real checkpoints are "fl_phase3_adaptive_final.pth" etc (a
        # "phase3_" prefix baked in), which a naive f"fl_{mechanism}_{seed_tag}" would miss.
        base = MECHANISM_CKPT[mechanism].removesuffix("_final.pth")
        ckpt_name = f"{base}_{seed_tag}_final.pth"
    else:
        ckpt_name = MECHANISM_CKPT[mechanism]
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    print(f"Loaded {mechanism}: rounds={ckpt['rounds']}, "
          f"final_round_acc={ckpt['final_eval']['accuracy'] if ckpt['final_eval'] else None}")

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    if limit:
        # real, format-diverse smoke subset: a few of each of the 3 real formats
        by_fmt = {}
        for e in manifest:
            by_fmt.setdefault(e["format"], []).append(e)
        manifest = [e for fmt_list in by_fmt.values() for e in fmt_list[:limit]]
    print(f"Scoring {len(manifest)} real eval_300 scans against {mechanism}...\n")

    suffix = "_smoke" if limit else ""
    seed_suffix = f"_{seed_tag}" if seed_tag else ""
    if mechanism == "fedper":
        backbone_keys = [k for k in ckpt["global_state"] if is_backbone_key(k)]
        for client_name, head_state in ckpt["client_heads"].items():
            state = {**{k: ckpt["global_state"][k] for k in backbone_keys}, **head_state}
            model = build_model(state)
            results = score_manifest(model, manifest, f"fedper/{client_name}")
            out_path = os.path.join(HERE, f"score_300_fl_fedper_{client_name}{seed_suffix}{suffix}.json")
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"Saved: {out_path}")
    else:
        model = build_model(ckpt["global_state"])
        results = score_manifest(model, manifest, mechanism)
        out_path = os.path.join(HERE, f"score_300_fl_{mechanism}{seed_suffix}{suffix}.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mechanism", choices=list(MECHANISM_CKPT.keys()))
    ap.add_argument("--limit", type=int, default=None,
                     help="Per-format sample count for a smoke test (e.g. 2 -> ~6 real samples)")
    ap.add_argument("--seed-tag", type=str, default=None,
                     help="Score a seed-variance rerun's checkpoint (e.g. seed2, seed3) instead of the original")
    args = ap.parse_args()
    main(args.mechanism, limit=args.limit, seed_tag=args.seed_tag)
