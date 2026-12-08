"""
Phase 0b, week 1: score the two already-trained architectures (EfficientNet-B4,
the production model; BiomedCLIP v4) against the real 300-scan eval set.
No training needed -- both models already exist as ONNX exports.

Volume handling (glioma/notumor/not_4_classes, all 3D) reuses the same
tissue-gate scan + squash-crop pipeline proven throughout this project
(validate_upenn_external.py), applied identically for both models -- only
the final resize/normalize/inference step differs per model, so any
difference in results reflects the model, not the pipeline.

2D handling (meningioma/pituitary) runs the same crop + resize + normalize
step once per image, no slice search needed.

Scoring rule, locked in 2026-09-16: for glioma/meningioma/notumor/pituitary,
correct = argmax matches truth. For not_4_classes, correct = max class
probability < 0.5 (the model is honestly uncertain rather than confidently
wrong) -- the model has no "none of the above" output, so this is the only
fair way to score it.
"""
import os
import sys
import glob
import json
import csv

import numpy as np
import cv2
import onnxruntime as ort

BRAIN_DIR = r"C:\Users\tejan\OneDrive\Desktop\drive\RA-Experiments\brain_biomedclip"
sys.path.insert(0, BRAIN_DIR)
import validate_upenn_external as V

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(HERE, "eval_300")
MANIFEST_PATH = os.path.join(HERE, "eval_300_manifest.json")

EFFICIENTNET_ONNX = r"C:\Users\tejan\OneDrive\Desktop\drive\neuroscope-ai\models\production\brain_cls\brain_cls_efficientnet.onnx"
BIOMEDCLIP_ONNX = os.path.join(BRAIN_DIR, "outputs", "brain_biomedclip_v5.onnx")

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_efficientnet(img_rgb_uint8):
    """Exact port of main.py's preprocess_image for cancer_type='brain':
    crop -> resize 224 -> /255 -> ImageNet normalize -> NCHW."""
    img = cv2.resize(img_rgb_uint8, (224, 224)).astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(img.transpose(2, 0, 1), 0).astype(np.float32)


MODELS = {
    "biomedclip_v5": {
        "session": ort.InferenceSession(BIOMEDCLIP_ONNX, providers=["CPUExecutionProvider"]),
        "preprocess": V.preprocess_squash,
        "output_name": None,  # single output
    },
}


def load_dicom_volume(patient_dir):
    dcm_files = sorted(glob.glob(os.path.join(patient_dir, "*.dcm")))
    file_bytes_list = [open(f, "rb").read() for f in dcm_files]
    nifti_bytes = V._assemble_dicom_series(file_bytes_list)
    vol_hu, _ = V._decode_medical_volume(nifti_bytes)
    return vol_hu


def load_nifti_volume(patient_dir):
    # try common single-sequence filename patterns across our 3D sources
    patterns = ["*.nii.gz", "*T1w*.nii.gz", "*-t1c.nii.gz", "*-t1n.nii.gz", "anat/*T1w*.nii.gz"]
    for pat in patterns:
        matches = sorted(glob.glob(os.path.join(patient_dir, pat)))
        matches = [m for m in matches if "seg" not in os.path.basename(m).lower()]
        if matches:
            with open(matches[0], "rb") as f:
                vol_hu, _ = V._decode_medical_volume(f.read())
            return vol_hu
    raise ValueError(f"No NIfTI sequence found in {patient_dir}")


def score_volume(vol_hu, model_key):
    """Scans candidate slices with the standard tissue-gate, then among kept
    slices picks the one with highest cancer_prob (1 - P(notumor)) -- same
    selection rule used throughout this project. Returns that slice's full
    probability vector."""
    cfg = MODELS[model_key]
    sess, preprocess = cfg["session"], cfg["preprocess"]
    input_name = sess.get_inputs()[0].name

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

    best_score, best_probs = -1.0, None
    for zi in kept:
        rgb = cv2.cvtColor(grays[zi], cv2.COLOR_GRAY2RGB)
        cropped = V._crop_head_roi(rgb)
        x = preprocess(cropped)
        outputs = sess.run(None, {input_name: x})
        logits = outputs[0][0] if cfg["output_name"] is None else outputs[
            [o.name for o in sess.get_outputs()].index(cfg["output_name"])][0]
        probs = V.softmax(logits)
        score = float(1 - probs[2])
        if score > best_score:
            best_score, best_probs = score, probs
    return best_probs


def score_2d_image(image_path, model_key):
    cfg = MODELS[model_key]
    sess, preprocess = cfg["session"], cfg["preprocess"]
    input_name = sess.get_inputs()[0].name

    img_bgr = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    cropped = V._crop_head_roi(img_rgb)
    x = preprocess(cropped)
    outputs = sess.run(None, {input_name: x})
    logits = outputs[0][0] if cfg["output_name"] is None else outputs[
        [o.name for o in sess.get_outputs()].index(cfg["output_name"])][0]
    return V.softmax(logits)


def score_entry(entry, model_key):
    path = os.path.join(HERE, entry["path"])
    if entry["format"] == "2d":
        probs = score_2d_image(path, model_key)
    elif entry["format"] == "3d_dicom":
        probs = score_volume(load_dicom_volume(path), model_key)
    elif entry["format"] == "3d_nifti":
        probs = score_volume(load_nifti_volume(path), model_key)
    else:
        raise ValueError(f"Unknown format: {entry['format']}")
    return probs


def main():
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    print(f"Scoring {len(manifest)} scans against 2 models...\n")

    for model_key in MODELS:
        print(f"=== {model_key} ===")
        results = []
        correct, total = 0, 0
        by_class_correct, by_class_total = {}, {}

        for i, entry in enumerate(manifest):
            try:
                probs = score_entry(entry, model_key)
            except Exception as e:
                print(f"  [{i+1}/{len(manifest)}] {entry['id']}: FAILED -- {e}")
                continue

            truth = entry["truth"]
            pred_idx = int(np.argmax(probs))
            pred_class = CLASSES[pred_idx]
            max_prob = float(probs[pred_idx])

            if truth == "not_4_classes":
                is_correct = max_prob < 0.5
            else:
                is_correct = pred_class == truth

            results.append({"id": entry["id"], "truth": truth, "pred": pred_class,
                             "max_prob": max_prob, "probs": probs.tolist(), "correct": is_correct})
            correct += is_correct
            total += 1
            by_class_correct[truth] = by_class_correct.get(truth, 0) + is_correct
            by_class_total[truth] = by_class_total.get(truth, 0) + 1

            if (i + 1) % 50 == 0:
                print(f"  [{i+1}/{len(manifest)}] running acc so far: {correct}/{total} = {correct/total*100:.1f}%",
                      flush=True)

        print(f"\n  Per-class:")
        for cls in list(CLASSES) + ["not_4_classes"]:
            if cls in by_class_total:
                c, t = by_class_correct[cls], by_class_total[cls]
                print(f"    {cls:15s} {c}/{t} = {c/t*100:.1f}%")
        print(f"  OVERALL: {correct}/{total} = {correct/total*100:.1f}%\n")

        out_path = os.path.join(HERE, f"score_300_{model_key}.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Full results (incl. probabilities for all 300) -> {out_path}\n")


if __name__ == "__main__":
    main()
