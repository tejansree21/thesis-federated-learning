"""Client-side confound probe: can the label be predicted from nuisance-only features (scanner, site, protocol)?

mode="legacy"            exactly the thesis rule (fl/confound_probe.py, live/fl_core.py): softmax regression fit AND
                         scored on the same data, dampening = max(0.2, 1 - accuracy), single-class -> 1.0.
                         Known flaw (thesis section 6.3): accuracy is never compared with chance and is measured in-sample,
                         so a multi-class client is cut for merely having several classes.
mode="chance_corrected"  EXPERIMENTAL, not evaluated on the thesis data. Scores on a held-out 30% and measures accuracy
                         ABOVE the majority-class rate, so a client whose nuisance features carry no label information
                         keeps a weight near 1.0.
"""
import numpy as np

MIN_WEIGHT = 0.2
MODES = ("legacy", "chance_corrected")


def _fit_softmax(Xb, t, k, iters=300, lr=0.5):
    W = np.zeros((Xb.shape[1], k))
    for _ in range(iters):
        z = Xb @ W
        z -= z.max(1, keepdims=True)
        pr = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        pr[np.arange(len(t)), t] -= 1
        W -= lr * Xb.T @ pr / len(t)
    return W


def _design(Z, mean, std):
    return np.hstack([(Z - mean) / (std + 1e-9), np.ones((len(Z), 1))])


def dampening(nuis, y, mode="legacy", seed=0, min_weight=MIN_WEIGHT):
    """Returns (dampening in [min_weight, 1], score or None)."""
    assert mode in MODES, f"unknown probe mode {mode!r}"
    nuis, y = np.asarray(nuis, float), np.asarray(y)
    classes = np.unique(y)
    if len(classes) < 2:
        return 1.0, None                       # nothing to confound within a single class
    idx = {c: i for i, c in enumerate(classes)}
    t = np.array([idx[v] for v in y])
    if mode == "legacy":
        Xb = _design(nuis, nuis.mean(0), nuis.std(0))
        W = _fit_softmax(Xb, t, len(classes))
        score = float(((Xb @ W).argmax(1) == t).mean())
        return max(min_weight, 1.0 - score), score
    if len(y) < 20:
        return 1.0, None                       # too few examples to hold any out; refuse to guess
    order = np.random.default_rng(seed).permutation(len(y))
    n_te = max(5, int(round(0.3 * len(y))))
    te, tr = order[:n_te], order[n_te:]
    mean, std = nuis[tr].mean(0), nuis[tr].std(0)
    W = _fit_softmax(_design(nuis[tr], mean, std), t[tr], len(classes))
    acc = float(((_design(nuis[te], mean, std) @ W).argmax(1) == t[te]).mean())
    maj = float(np.bincount(t[te]).max() / len(te))
    excess = 0.0 if maj >= 1.0 else max(0.0, (acc - maj) / (1.0 - maj))
    return max(min_weight, 1.0 - excess), excess
