"""
Confound-Aware Federated Aggregation -- the core detection probe.

Motivation, real not hypothetical: brain v4 (RealActivity Imaging engineering
track, 2026-09-16) learned "real 3D-clinical-derived slice -> glioma" instead
of real tumor features, because its notumor class was 100% pre-cropped 2D
Kaggle-style JPEGs while its glioma class was ~74% real 3D-extracted clinical
slices. It scored 100% on every glioma-only eval cohort tried and 0/95 on
real healthy 3D brain volumes. The failure was invisible to accuracy alone --
it only showed up once a genuinely different class from a genuinely different
format entered the test.

This module answers, per federated client, before any training round: "is
this client's class label predictable from something that has nothing to do
with the disease?" -- e.g. file compression history, resolution, blur,
intensity statistics -- rather than real clinical content.

Design choice, deliberate: the probe is a SHALLOW classifier (logistic
regression) over a handful of scalar nuisance features, not a CNN. A CNN
given raw pixels could legitimately learn real tumor features and produce a
high score for the right reasons, which would make the probe useless as a
confound detector. Restricting it to nuisance-only scalar features means a
high score can only mean one thing: the label leaks through something that
isn't disease.
"""
import os
import io

import numpy as np
import cv2
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def extract_nuisance_features(image_path: str) -> np.ndarray:
    """Scalar features chosen to carry ~zero clinical information on their
    own, but to differ systematically between a freshly-saved JPEG (from a
    raw DICOM/NIfTI slice) and a JPEG that has already been through one or
    more prior compression/cropping cycles (typical of aggregated Kaggle-
    style sets)."""
    file_size = os.path.getsize(image_path)

    img_pil = Image.open(image_path).convert("L")
    w, h = img_pil.size
    aspect_ratio = w / max(h, 1)
    arr = np.array(img_pil, dtype=np.float64)

    # Laplacian variance: a blur/sharpness proxy, sensitive to prior resizing.
    laplacian_var = float(cv2.Laplacian(arr, cv2.CV_64F).var())

    # Shannon entropy of the intensity histogram.
    hist, _ = np.histogram(arr, bins=256, range=(0, 255), density=True)
    hist = hist[hist > 0]
    entropy = float(-np.sum(hist * np.log2(hist)))

    mean_intensity = float(arr.mean())
    std_intensity = float(arr.std())

    # Re-compression delta: save the image at a fixed JPEG quality and compare
    # byte size to the original. An image with little prior compression
    # history compresses differently than one that has already been through
    # a lossy round trip.
    buf = io.BytesIO()
    img_pil.save(buf, format="JPEG", quality=90)
    recompressed_size = len(buf.getvalue())
    recompression_ratio = recompressed_size / max(file_size, 1)

    return np.array([
        file_size, aspect_ratio, laplacian_var, entropy,
        mean_intensity, std_intensity, recompression_ratio,
    ], dtype=np.float64)


# Feature groups, split deliberately after finding that blur/entropy/
# intensity CAN differ between real classes even within one clean, single-
# source dataset (verified 2026-09-16: Nickparvar's own Kaggle glioma vs
# notumor images differ ~100x in Laplacian variance, despite being the same
# file format -- likely because that set is itself a merge of Cheng figshare
# + SARTAJ + Br35H, each curated separately). Only FILE_NUISANCE features
# can differ purely because of processing/acquisition HISTORY, never because
# of what the image actually shows -- those are the only ones a "format
# confound" claim can be pinned on. CONTENT_STATS are reported separately as
# a diagnostic, not folded into the confound score, since a high content-
# stats score could mean a real confound OR genuine disease signal and this
# probe can't tell those apart on its own.
FEATURE_NAMES = ["file_size", "aspect_ratio", "laplacian_var", "entropy",
                  "mean_intensity", "std_intensity", "recompression_ratio"]
FILE_NUISANCE_IDX = [0, 1, 6]   # file_size, aspect_ratio, recompression_ratio
CONTENT_STATS_IDX = [2, 3, 4, 5]  # laplacian_var, entropy, mean/std intensity


def _cv_score(X, y, n_splits):
    n_splits = min(n_splits, min(np.bincount(y)))
    if n_splits < 2:
        return None, None
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, y, cv=cv)
    return float(scores.mean()), float(scores.std())


def compute_confound_score(samples: list[tuple[str, str]], n_splits: int = 5) -> dict:
    """samples: list of (image_path, class_label) for ONE simulated client.

    Returns TWO separate scores:
      - confound_score: cross-validated accuracy using ONLY pure file-handling
        nuisance features (file size, aspect ratio, recompression signature).
        This is the real confound-aware aggregation signal -- a high value
        here can only mean the label leaks through processing history, since
        these features cannot reflect real clinical content by construction.
      - content_stats_score: same idea but using blur/entropy/intensity
        instead. Reported for diagnostic visibility only -- a high value here
        is informative (something about this client's images differs by
        class) but ambiguous (could be a dataset-curation confound, or could
        be genuine disease-related signal), so it does NOT drive aggregation
        weighting on its own.
    """
    X_all = np.stack([extract_nuisance_features(p) for p, _ in samples])
    labels = [lbl for _, lbl in samples]
    classes = sorted(set(labels))
    y = np.array([classes.index(lbl) for lbl in labels])
    baseline = max(np.bincount(y)) / len(y)

    confound_mean, confound_std = _cv_score(X_all[:, FILE_NUISANCE_IDX], y, n_splits)
    content_mean, content_std = _cv_score(X_all[:, CONTENT_STATS_IDX], y, n_splits)

    if confound_mean is None:
        return {"confound_score": None, "baseline": baseline, "n": len(samples),
                "note": "too few samples per class for cross-validation"}

    return {
        "confound_score": confound_mean,
        "confound_score_std": confound_std,
        "content_stats_score": content_mean,
        "content_stats_score_std": content_std,
        "baseline": float(baseline),
        "above_baseline": float(confound_mean - baseline),
        "content_above_baseline": float(content_mean - baseline) if content_mean is not None else None,
        "n": len(samples),
        "classes": classes,
    }
