"""
One simulated hospital. Runs as its own process / container. Its data is generated HERE, from its own id, and is never
sent anywhere: the only things that leave are model parameters (or backbone-only / control-variate deltas) and a few
scalar metrics. It long-polls the server for a task, trains locally, and posts the update.

Env: HOSPITAL_ID (required), SERVER_URL (default http://127.0.0.1:8080), LATENCY_MS (simulated network delay).
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np

import fl_core as core

SERVER = os.environ.get("SERVER_URL", "http://127.0.0.1:8080").rstrip("/")
HID = os.environ.get("HOSPITAL_ID", "")
LATENCY = float(os.environ.get("LATENCY_MS", "0")) / 1000.0


def call(path, payload=None, timeout=40):
    req = urllib.request.Request(SERVER + path, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def say(msg):
    print(f"[{HID}] {msg}", flush=True)


class Hospital:
    def __init__(self, hid):
        self.id = hid
        self.cfg = core.HOSPITALS[hid]
        self.data = core.make_hospital_data(hid)
        self.Xte, self.yte = core.make_test_set()
        self.head = None                         # FedPer: this hospital's own, never-uploaded classifier head
        self.c_local = core.zeros_like_params()  # SCAFFOLD: this hospital's control variate
        self.probe = None                        # confound-aware: (dampening, score), computed once (fixed seed)
        self.n = len(self.data["ytr"])

    def info(self):
        present = sorted({core.CLASSES[k] for k in set(self.data["ytr"].tolist())})
        return dict(id=self.id, label=self.cfg["label"], modality=self.cfg["modality"], n=self.n, classes=present)

    def handle(self, task):
        mech, r = task["mechanism"], task["round"]
        if r == 1:                       # a new run starts: forget the previous run's SCAFFOLD variate and FedPer head
            self.c_local = core.zeros_like_params()
            self.head = None
        call("/api/status", dict(id=self.id, task_id=task["task_id"], phase="training"))
        time.sleep(LATENCY)                                              # model download
        t0 = time.time()
        gp = core.unpack(task["params"])
        if mech == "fedper":                                             # backbone from the server, head stays here
            if self.head is not None:
                gp[2], gp[3] = self.head[0].copy(), self.head[1].copy()
        c_glob = core.unpack(task["c"]) if mech == "scaffold" else None
        start = [a.copy() for a in gp]
        p, loss, steps = core.local_train(
            start, self.data["Xtr"], self.data["ytr"], task["epochs"], task["lr"], mu=task["mu"], global_params=gp,
            c_global=c_glob, c_local=self.c_local if c_glob is not None else None, seed=core._seed("train", self.id, r))
        val_acc = core.evaluate(p, self.data["Xva"], self.data["yva"])[1]
        up = dict(id=self.id, task_id=task["task_id"], n=self.n, train_loss=loss, val_acc=val_acc, steps=steps)
        if mech == "fedper":
            self.head = [p[2].copy(), p[3].copy()]
            up["personal_acc"] = core.evaluate(p, self.Xte, self.yte)[1]
            up["params"] = core.pack([p[i] for i in core.BACKBONE])      # backbone only
        else:
            up["params"] = core.pack(p)
        if mech == "confound":
            if self.probe is None:
                self.probe = core.confound_probe(self.data["nuis"], self.data["ytr"])
            up["dampening"], up["score"] = self.probe
        if mech == "scaffold":                                           # option-II control variate update
            c_new = [self.c_local[i] - c_glob[i] + (gp[i] - p[i]) / (max(steps, 1) * task["lr"]) for i in range(4)]
            up["c_delta"] = core.pack([c_new[i] - self.c_local[i] for i in range(4)])
            self.c_local = c_new
        up["train_ms"] = (time.time() - t0) * 1000
        time.sleep(LATENCY)                                              # upload
        call("/api/update", up)
        say(f"round {r} {mech}: loss {loss:.3f} val {val_acc:.2f} -> uploaded {len(up['params']) // 1024} KB (parameters only)")

    def run(self):
        while True:
            try:
                call("/api/register", self.info())
                break
            except Exception as e:  # noqa: BLE001 - server not up yet
                say(f"waiting for server ({type(e).__name__})")
                time.sleep(1.0)
        say(f"registered: {self.n} local training images, classes {self.info()['classes']}")
        after = 0
        while True:
            try:
                t = call(f"/api/task?id={self.id}&after={after}", timeout=40)
            except Exception as e:  # noqa: BLE001
                say(f"server unreachable ({type(e).__name__}); retrying")
                time.sleep(1.0)
                continue
            if t.get("wait"):
                continue
            after = t["task_id"]
            if self.id in t["selected"]:
                try:
                    self.handle(t)
                except Exception as e:  # noqa: BLE001 - a failed round must not kill the hospital
                    say(f"round failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    if HID not in core.HOSPITALS:
        sys.exit(f"HOSPITAL_ID must be one of {sorted(core.HOSPITALS)}")
    Hospital(HID).run()
