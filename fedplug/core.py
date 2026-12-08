"""Framework-neutral helpers. A model is a list of numpy arrays ("tensors"); that is the whole contract with the
aggregation rules, which is why they work for any model that can expose its weights that way."""
import hashlib

import numpy as np


def stable_seed(*parts):
    """Deterministic 32-bit seed from arbitrary parts (same scheme as the live demo's core._seed)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def weighted_average(items, idx=None):
    """items: [(tensors, weight)]. Averages every tensor that is not None (or just `idx`). Returns {index: array}.
    All items must agree on which tensors are present, so a client cannot silently upload a tensor others kept."""
    assert items, "no client updates to aggregate"
    present = [i for i, a in enumerate(items[0][0]) if a is not None]
    for tensors, _ in items:
        assert [i for i, a in enumerate(tensors) if a is not None] == present, "clients disagree on uploaded tensors"
    idx = present if idx is None else list(idx)
    tot = float(sum(w for _, w in items))
    assert tot > 0 and np.isfinite(tot), f"aggregation weights must sum to a positive finite number, got {tot}"
    return {i: sum(t[i] * (w / tot) for t, w in items) for i in idx}


def nbytes(tensors):
    return int(sum(a.nbytes for a in tensors if a is not None))


def all_finite(tensors):
    return all(np.all(np.isfinite(a)) for a in tensors if a is not None)
