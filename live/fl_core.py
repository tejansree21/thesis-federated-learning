"""
Numpy-only core of the LIVE federated demo: a synthetic stand-in for the thesis's brain-MRI task, a tiny MLP, the
local training step of every mechanism, and the server-side aggregation rules. No torch, no real patient data.

STAND-IN, stated plainly: the eight "hospitals" mirror the real partition of the thesis (which hospital holds which
classes, relative sizes, 2D-public vs 3D-derived source, one confounded scanner), but the images are 12x12
synthetic blobs and the model is a 144-32-4 MLP, so a round takes milliseconds instead of ~19 minutes. Numbers
from this demo say nothing about BiomedCLIP accuracy; they show how each mechanism BEHAVES on a non-IID split.
"""
import base64
import hashlib

import numpy as np

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
SIDE, D, HID, K = 12, 144, 32, 4
SHAPES = [(D, HID), (HID,), (HID, K), (K,)]          # W1, b1, W2, b2
BACKBONE = [0, 1]                                    # FedPer: W1, b1 shared, (W2, b2) stay local
HEAD = [2, 3]
PROBE_MIN_WEIGHT = 0.2                               # same floor as fl/confound_probe.py

# id: label, source group, class mix (relative counts), live train size (real train n / 20),
#     scanner (gain, offset, noise), nuisance mean, confound strength (class-dependent nuisance)
HOSPITALS = {
    "kaggle_nickparvar":   dict(label="Kaggle (Nickparvar)", modality="2d_public", mix=[1400, 1400, 1400, 1400], n=238, scanner=(1.00, 0.00, 0.30), nuis=(0.0, 0.0, 0.0), confound=0.0),
    "kaggle_sartaj_br35h": dict(label="Kaggle (Sartaj+BR35H)", modality="2d_public", mix=[826, 822, 1895, 827], n=186, scanner=(1.10, 0.05, 0.35), nuis=(0.1, -0.1, 0.0), confound=0.0),
    "cheng_figshare":      dict(label="Cheng (Figshare)", modality="2d_public", mix=[1426, 708, 0, 930], n=130, scanner=(0.90, -0.05, 0.35), nuis=(0.0, 0.2, -0.1), confound=0.5),
    "utsw_glioma":         dict(label="UTSW", modality="3d_derived", mix=[1, 0, 0, 0], n=212, scanner=(1.15, 0.10, 0.40), nuis=(0.2, 0.0, 0.1), confound=0.0),
    "openneuro_eu_gbm":    dict(label="OpenNeuro EU-GBM", modality="3d_derived", mix=[1, 0, 0, 0], n=107, scanner=(0.95, -0.10, 0.40), nuis=(-0.2, 0.1, 0.0), confound=0.0),
    "upenn_gbm_train":     dict(label="UPenn-GBM", modality="3d_derived", mix=[1, 0, 0, 0], n=101, scanner=(1.05, 0.00, 0.40), nuis=(0.0, -0.2, 0.2), confound=0.0),
    "remind_glioma":       dict(label="ReMIND", modality="3d_derived", mix=[1, 0, 0, 0], n=14, scanner=(0.85, 0.05, 0.45), nuis=(0.1, 0.1, -0.2), confound=0.0),
    "aomic_notumor":       dict(label="AOMIC", modality="3d_derived", mix=[0, 0, 1, 0], n=247, scanner=(1.00, -0.05, 0.30), nuis=(-0.1, 0.0, 0.0), confound=0.0),
}

_yy, _xx = np.mgrid[0:SIDE, 0:SIDE]


def _blob(cx, cy, s, a):
    return a * np.exp(-((_xx - cx) ** 2 + (_yy - cy) ** 2) / (2 * s * s))


_BRAIN = 0.4 * np.exp(-(((_xx - 5.5) / 5.0) ** 2 + ((_yy - 5.5) / 5.5) ** 2))


def _image(k, rng):
    j = rng.normal(0, 0.8, 4)
    if k == 0:
        lesion = _blob(3.5 + j[0], 3.5 + j[1], 1.8, 0.9)
    elif k == 1:
        lesion = _blob(8.5 + j[0], 3.0 + j[1], 1.4, 0.9) + _blob(8.5 + j[2], 4.8 + j[3], 1.0, 0.5)
    elif k == 3:
        lesion = _blob(6.0 + j[0], 9.0 + j[1], 1.0, 0.9)
    else:
        lesion = 0.0
    return _BRAIN + lesion


def _seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def make_hospital_data(hid):
    """Deterministic local data of one hospital. Called INSIDE the hospital's own process/container only."""
    h = HOSPITALS[hid]
    rng = np.random.default_rng(_seed("data", hid))
    n_total = int(round(h["n"] / 0.85))
    p = np.array(h["mix"], float)
    p /= p.sum()
    y = rng.choice(K, size=n_total, p=p)
    gain, offset, noise = h["scanner"]
    X = np.empty((n_total, D))
    for i, k in enumerate(y):
        X[i] = (gain * _image(k, rng) + offset + rng.normal(0, noise, (SIDE, SIDE))).ravel()
    nuis = rng.normal(0, 0.15, (n_total, 3)) + np.array(h["nuis"])
    nuis[:, 0] += h["confound"] * (y - 1.5)            # a scanner/protocol feature that tracks the label here
    n_val = n_total - h["n"]
    return dict(Xtr=X[n_val:], ytr=y[n_val:], Xva=X[:n_val], yva=y[:n_val], nuis=nuis[n_val:])


def make_test_set(n_per_class=200):
    """Shared held-out test set (balanced, neutral scanner). Deterministic, so server and hospitals agree on it."""
    rng = np.random.default_rng(_seed("test"))
    y = np.repeat(np.arange(K), n_per_class)
    X = np.stack([(_image(k, rng) + rng.normal(0, 0.3, (SIDE, SIDE))).ravel() for k in y])
    return X, y


# ------------------------------------------------------------------ model
def init_params(seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, np.sqrt(2 / D), (D, HID)), np.zeros(HID), rng.normal(0, np.sqrt(2 / HID), (HID, K)), np.zeros(K)]


def _forward(p, X):
    h = np.maximum(X @ p[0] + p[1], 0)
    z = h @ p[2] + p[3]
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return h, e / e.sum(1, keepdims=True)


def evaluate(p, X, y):
    _, pr = _forward(p, X)
    loss = float(-np.log(np.clip(pr[np.arange(len(y)), y], 1e-12, None)).mean())
    return loss, float((pr.argmax(1) == y).mean())


def _grads(p, X, y):
    h, pr = _forward(p, X)
    d = pr.copy()
    d[np.arange(len(y)), y] -= 1
    d /= len(y)
    dh = (d @ p[2].T) * (h > 0)
    return [X.T @ dh, dh.sum(0), h.T @ d, d.sum(0)]


def local_train(params, X, y, epochs, lr, batch=32, mu=0.0, global_params=None, c_global=None, c_local=None, seed=0):
    """One hospital's local step. mu > 0 adds the FedProx proximal pull to `global_params`; (c_global, c_local) apply
    SCAFFOLD's control-variate correction (plain SGD, as that derivation assumes). Returns (params, mean loss, steps)."""
    p = [a.copy() for a in params]
    rng = np.random.default_rng(seed)
    losses, steps = [], 0
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            idx = order[s:s + batch]
            g = _grads(p, X[idx], y[idx])
            for i in range(4):
                if mu > 0 and global_params is not None:
                    g[i] = g[i] + mu * (p[i] - global_params[i])
                if c_global is not None:
                    g[i] = g[i] - c_local[i] + c_global[i]
                p[i] = p[i] - lr * g[i]
            steps += 1
        losses.append(evaluate(p, X, y)[0])
    return p, float(np.mean(losses)), steps


def confound_probe(nuis, y, iters=300, lr=0.5):
    """Client-side confound score, mirroring fl/confound_probe.py: softmax regression predicting the label from
    nuisance-only features, accuracy fit AND scored on the same data (no chance correction). Single-class -> None."""
    classes = np.unique(y)
    if len(classes) < 2:
        return 1.0, None
    idx = {c: i for i, c in enumerate(classes)}
    t = np.array([idx[v] for v in y])
    Xb = np.hstack([(nuis - nuis.mean(0)) / (nuis.std(0) + 1e-9), np.ones((len(y), 1))])
    W = np.zeros((Xb.shape[1], len(classes)))
    for _ in range(iters):
        z = Xb @ W
        z -= z.max(1, keepdims=True)
        pr = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        pr[np.arange(len(t)), t] -= 1
        W -= lr * Xb.T @ pr / len(t)
    score = float(((Xb @ W).argmax(1) == t).mean())
    return max(PROBE_MIN_WEIGHT, 1.0 - score), score


# ------------------------------------------------------------------ aggregation (server side)
def weighted_average(items, which=None):
    """items: [(params, weight)]; `which` limits the averaged tensors (FedPer: backbone only)."""
    which = list(range(4)) if which is None else which
    tot = sum(w for _, w in items)
    return {i: sum(p[i] * w for p, w in items) / tot for i in which}


def agg_weight(mechanism, n, update, agent_weight=None):
    """Aggregation weight of one hospital's update, as in fl/run_experiment.py and fl/run_phase3.py."""
    if mechanism == "adaptive":
        return n * max(update["val_acc"], 0.05)
    if mechanism == "confound":
        return n * update["dampening"]
    if mechanism == "agent":
        return agent_weight
    return float(n)


# ------------------------------------------------------------------ wire format
def pack(arrs):
    return base64.b64encode(np.concatenate([np.asarray(a, np.float32).ravel() for a in arrs]).tobytes()).decode()


def unpack(s, which=None):
    """Inverse of pack(); `which` = indices of the tensors that were packed (default: all four)."""
    flat = np.frombuffer(base64.b64decode(s), np.float32).astype(np.float64)
    out, o = [], 0
    for i in (range(4) if which is None else which):
        sh = SHAPES[i]
        n = int(np.prod(sh))
        out.append(flat[o:o + n].reshape(sh))
        o += n
    return out


def zeros_like_params():
    return [np.zeros(s) for s in SHAPES]
