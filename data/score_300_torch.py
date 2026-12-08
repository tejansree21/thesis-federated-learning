"""
Generic PyTorch-based scorer for the 3 new architectures (ConvNeXt, ResNet-50,
custom CNN) against the real 300-scan eval set -- same tissue-gate + crop
pipeline as score_300.py, same scoring rule (argmax for the 4 named classes,
max_prob < 0.5 counts as correct for not_4_classes), just reading PyTorch
checkpoints directly instead of ONNX (no export needed for the Phase 0b
selection decision itself).

Usage: python score_300_torch.py <model_name>
  model_name in {convnext, resnet50, customcnn}
"""
import os
import sys
import glob
import json

import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

BRAIN_DIR = r"C:\Users\tejan\OneDrive\Desktop\drive\RA-Experiments\brain_biomedclip"
sys.path.insert(0, BRAIN_DIR)
import validate_upenn_external as V

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(HERE, "eval_300")
MANIFEST_PATH = os.path.join(HERE, "eval_300_manifest.json")
CKPT_DIR = os.path.join(BRAIN_DIR, "checkpoints")

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_CLASSES = 4
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_convnext():
    weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
    model = models.convnext_tiny(weights=None)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, N_CLASSES)
    ckpt = torch.load(os.path.join(CKPT_DIR, "brain_convnext_tiny_best.pth"), map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, weights.transforms(), ckpt  # exact same transform used in train_convnext.py


def build_resnet50():
    weights = models.ResNet50_Weights.IMAGENET1K_V1
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, N_CLASSES)
    ckpt = torch.load(os.path.join(CKPT_DIR, "brain_resnet50_best.pth"), map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, weights.transforms(), ckpt  # exact same transform used in train_resnet50.py


def build_customcnn():
    sys.path.insert(0, BRAIN_DIR)
    from train_custom_cnn import CustomBrainCNN
    model = CustomBrainCNN()
    ckpt = torch.load(os.path.join(CKPT_DIR, "brain_custom_cnn_best.pth"), map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                              transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return model, tf, ckpt


BUILDERS = {"convnext": build_convnext, "resnet50": build_resnet50, "customcnn": build_customcnn}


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


def predict_probs(model, tf, img_rgb_uint8):
    x = tf(Image.fromarray(img_rgb_uint8)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)[0].cpu().numpy()
    return V.softmax(logits)


def score_volume(model, tf, vol_hu):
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
        probs = predict_probs(model, tf, cropped)
        score = float(1 - probs[2])
        if score > best_score:
            best_score, best_probs = score, probs
    return best_probs


def main(model_name):
    builder = BUILDERS[model_name]
    model, tf, ckpt = builder()
    model.to(DEVICE).eval()
    print(f"Loaded {model_name}: epoch {ckpt['epoch']}, best_acc={ckpt['best_acc']:.4f}")

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    print(f"Scoring {len(manifest)} scans against {model_name}...\n")

    results = []
    correct, total = 0, 0
    by_class_correct, by_class_total = {}, {}

    for i, entry in enumerate(manifest):
        path = os.path.join(HERE, entry["path"])
        try:
            if entry["format"] == "2d":
                img_rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
                cropped = V._crop_head_roi(img_rgb)
                probs = predict_probs(model, tf, cropped)
            elif entry["format"] == "3d_dicom":
                probs = score_volume(model, tf, load_dicom_volume(path))
            elif entry["format"] == "3d_nifti":
                probs = score_volume(model, tf, load_nifti_volume(path))
        except Exception as e:
            print(f"  [{i+1}/{len(manifest)}] {entry['id']}: FAILED -- {e}")
            continue

        truth = entry["truth"]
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
            print(f"  [{i+1}/{len(manifest)}] running acc: {correct}/{total} = {correct/total*100:.1f}%", flush=True)

    print(f"\n  Per-class ({model_name}):")
    for cls in list(CLASSES) + ["not_4_classes"]:
        if cls in by_class_total:
            c, t = by_class_correct[cls], by_class_total[cls]
            print(f"    {cls:15s} {c}/{t} = {c/t*100:.1f}%")
    print(f"  OVERALL: {correct}/{total} = {correct/total*100:.1f}%\n")

    with open(os.path.join(HERE, f"score_300_{model_name}.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1])
