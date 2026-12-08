"""Cross-check: run every fedplug mechanism on the live demo's eight hospitals and compare with the audited curves in
live/live_run_results.json (default learning rate, 15 rounds). Six mechanisms agree exactly; FedPer differs by up to
1.38 points because the live demo scores each hospital's model straight after local training while fedplug scores the aggregated backbone
with the hospital's own head (see DESIGN.md). Run:  python -m fedplug.tests.check_vs_live_demo"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "live"))
import fl_core as core  # noqa: E402

from fedplug import ALL, simulate  # noqa: E402
from fedplug.adapters import MLPClient  # noqa: E402


def build():
    clients = []
    for hid in core.HOSPITALS:
        d = core.make_hospital_data(hid)
        clients.append(MLPClient(hid, d["Xtr"], d["ytr"], d["Xva"], d["yva"], d["nuis"]))
    groups = {h: v["modality"] for h, v in core.HOSPITALS.items()}
    return clients, groups


def make(name, groups):
    if name == "agent":
        return ALL["agent"](groups)
    return ALL[name]()


def main():
    ref = json.load(open(os.path.join(ROOT, "live", "live_run_results.json")))["default_lr_0.05_15_rounds"]
    Xte, yte = core.make_test_set()
    clients, groups = build()
    worst = 0.0
    for name in ["fedavg", "fedprox", "fedper", "adaptive", "confound", "scaffold", "agent"]:
        out = simulate(make(name, groups), clients, core.init_params(0), rounds=15, epochs=2, lr=0.05, test=(Xte, yte))
        mine = np.array([h["acc"] * 100 for h in out["history"]])
        live = np.array(ref[name]["acc"])
        gap = float(np.abs(mine - live).max())
        worst = max(worst, gap)
        print(f"{name:9s} final fedplug {mine[-1]:6.2f}  live {live[-1]:6.2f}  max |gap| over 15 rounds {gap:5.2f} pts")
    print(f"worst gap anywhere: {worst:.2f} pts")


if __name__ == "__main__":
    main()
