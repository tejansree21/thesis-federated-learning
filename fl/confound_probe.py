"""
Confound-Aware Federated Aggregation (Phase 3b) -- the custom 6th
mechanism. Each client runs a cheap self-check: an auxiliary probe tries
to predict the true class label using ONLY nuisance/format signals (file
size, aspect ratio, JPEG recompression ratio) -- never blur/entropy/
intensity, which could leak real content. A client whose label is
predictable from nuisance signals alone gets its backbone contribution
dampened.

Real design gap found and fixed during implementation (2026-09-21): the
probe is only meaningful on a client with more than one real class.  On a
single-class client (5 of this project's real 8 -- see Phase 1), a
constant predictor gets 100% "accuracy" trivially, with zero real
information about a format/label shortcut -- there is no other class to
have taken the shortcut FROM. Single-class clients return a neutral
dampening factor (1.0, unchanged) rather than being flagged as maximally
confounded, which is what a literal reading of the original design would
have done to 5 of 8 real clients for a reason that has nothing to do with
the actual confound this mechanism targets.
"""
import io
import os
import random

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression

MIN_WEIGHT = 0.2  # a confounded client still contributes something -- its
                   # personalization/local behavior isn't necessarily worthless,
                   # only its backbone's global influence is capped.
SAMPLE_SIZE = 300  # per client per round -- real feature extraction + a
                   # recompression pass is real I/O; a sample keeps this cheap.


def _nuisance_features(path):
    size_bytes = os.path.getsize(path)
    img = Image.open(path)
    w, h = img.size
    aspect = w / max(h, 1)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    recompression_ratio = buf.tell() / max(size_bytes, 1)
    return [size_bytes, aspect, recompression_ratio]


def confound_dampening(rows, base_dir, seed=42):
    """rows: list of dicts with real 'path' and 'class' keys for one
    client's local pool. Returns (dampening_factor, confound_score or None).
    dampening_factor multiplies that client's weight in aggregation."""
    classes = sorted(set(r["class"] for r in rows))
    if len(classes) < 2:
        return 1.0, None  # single-class client -- probe is vacuous, see docstring

    rng = random.Random(seed)
    sample = rng.sample(rows, min(SAMPLE_SIZE, len(rows)))
    class_to_idx = {c: i for i, c in enumerate(classes)}

    X, y = [], []
    for r in sample:
        try:
            X.append(_nuisance_features(os.path.join(base_dir, r["path"])))
            y.append(class_to_idx[r["class"]])
        except Exception:
            continue  # a real unreadable file shouldn't crash the whole probe
    if len(set(y)) < 2 or len(X) < 10:
        return 1.0, None  # sample happened to be degenerate -- don't dampen on noise

    X = np.array(X, dtype=np.float64)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    clf = LogisticRegression(max_iter=300)
    clf.fit(X, y)
    confound_score = clf.score(X, y)  # how well nuisance-only features predict the real label

    dampening = max(MIN_WEIGHT, 1.0 - confound_score)
    return dampening, confound_score
