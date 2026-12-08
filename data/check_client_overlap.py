"""Duplicate check between the 2D federated clients, and between the 2D evaluation images and the clients.
Why: the Nickparvar Kaggle set describes itself as a combination of the figshare (Cheng), Sartaj and Br35H sets, so clients built from those
sources may hold the same files. For every 2D image this computes the MD5 of the file (exact duplicate) and a 64-bit difference hash of the
8x9 grayscale thumbnail (near-duplicate: Hamming distance <= 4; this can also flag genuinely different but very similar slices, so near-duplicate
counts are an upper bound and are not visually confirmed). Writes data/client_overlap_check.json.  Needs the image folder (RA_EXP_2) and data/eval_300.
usage: python data/check_client_overlap.py [--images D:/path/to/ra_exp_2]"""
import argparse, csv, hashlib, json, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--images", default=r"D:\from desktop\ra exp 2"); args = ap.parse_args()
CLIENTS2D = ["kaggle_nickparvar", "kaggle_sartaj_br35h", "cheng_figshare"]
THR = 4

def sig(p):
    raw = open(p, "rb").read()
    im = Image.open(p).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten().astype(np.uint8)
    return hashlib.md5(raw).hexdigest(), bits

def load(paths):
    with ThreadPoolExecutor(8) as ex: return list(ex.map(sig, paths))

sets = {}
for n in CLIENTS2D:
    rows = list(csv.DictReader(open(os.path.join(HERE, "clients", n + ".csv"), encoding="utf-8")))
    sets[n] = load([os.path.join(args.images, r["path"]) for r in rows]); print(n, len(sets[n]), flush=True)
for cls in ("meningioma", "pituitary"):  # the 2D part of eval_300 comes from Nickparvar Testing
    d = os.path.join(HERE, "eval_300", cls)
    files = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    sets["eval_" + cls] = load(files); print("eval_" + cls, len(files), flush=True)

def compare(a, b):
    mb = {m for m, _ in sets[b]}
    exact = sum(1 for m, _ in sets[a] if m in mb)
    B = np.stack([x for _, x in sets[b]])
    near = sum(1 for _, x in sets[a] if (B != x).sum(axis=1).min() <= THR)
    return {"n_a": len(sets[a]), "n_b": len(sets[b]), "a_with_exact_duplicate_in_b": exact, "a_with_near_duplicate_in_b": near}
out = {"hamming_threshold": THR, "pairs": {}}
for a in CLIENTS2D:
    for b in CLIENTS2D:
        if a < b: out["pairs"][a + " vs " + b] = compare(a, b)
for e in ("eval_meningioma", "eval_pituitary"):
    for c in CLIENTS2D: out["pairs"][e + " vs " + c] = compare(e, c)
json.dump(out, open(os.path.join(HERE, "client_overlap_check.json"), "w"), indent=1); print(json.dumps(out, indent=1))
