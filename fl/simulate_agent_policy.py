"""Pure-arithmetic dynamics of the coordination agent over the real 8-client partition (no model, no
training). Shows what the policy does to who-gets-what-weight, including the implied class prior of the
aggregate update, which is the one place a class-blind policy can do damage on this partition."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from agent_policy import CoordinationAgent

d = json.load(open(os.path.join(HERE, "..", "data", "clients", "partition_summary.json")))
SIZES = {k: v["n_images"] for k, v in d.items()}
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
frac = {k: {c: v["class_counts"].get(c, 0) / v["n_images"] for c in CLASSES} for k, v in d.items()}
single = {k for k, v in d.items() if sum(1 for n in v["class_counts"].values() if n) == 1}

def report(label, w):
    t = sum(w.values()); s = {c: w[c] / t for c in w}
    prior = {c: sum(s[k] * frac[k][c] for k in s) for c in CLASSES}
    print(f"{label:<22} single-class clients' share {sum(s[k] for k in single):.3f} | class prior of aggregate "
          + " ".join(f"{c[:4]} {prior[c]:.3f}" for c in CLASSES))
    return s

fixed = report("fixed (FedProx, vol.)", {c: float(n) for c, n in SIZES.items()})
print("   per-client share:", {k[:9]: round(v, 3) for k, v in fixed.items()})
for kw in (dict(gain=0.5), dict(gain=0.5, max_boost=2.0), dict(gain=0.25)):
    a = CoordinationAgent(SIZES, **kw)
    r1 = r15 = None
    for r in range(1, 16):
        p = a.plan_round(r); a.observe(r, p.weights)
        if r in (1, 5, 15):
            s = report(f"agent {kw} r{r}", p.weights)
            if r == 15:
                print("   per-client share:", {k[:9]: round(v, 3) for k, v in s.items()})
                print("   boosts:", {k[:9]: round(v, 2) for k, v in p.boosts.items()})
                print("   modality shares:", {g: round(v, 3) for g, v in a.modality_shares(s).items()})
print("\nuniform class prior = 0.250 each")
