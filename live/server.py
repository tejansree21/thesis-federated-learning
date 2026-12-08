"""
Federated server + dashboard host for the LIVE demo. Pure standard library (+ numpy via fl_core).

Hospitals register, then long-poll /api/task. The server runs the rounds of the chosen mechanism: publish a task
(global parameters), wait for the selected hospitals' updates, aggregate, evaluate on the shared test set, record.
The server never receives images: /api/update carries parameters (or backbone-only / control-variate deltas) and
a handful of scalars; the byte counters on the dashboard are measured from the real request bodies.

Env: PORT (default 8080), ROUND_TIMEOUT_S (default 60).
"""
import json
import os
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

import sys

import fl_core as core

try:
    from agent_policy import CoordinationAgent
except ImportError:                                  # running from the repo (the container copies it next to this file)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fl"))
    from agent_policy import CoordinationAgent

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", "8080"))
ROUND_TIMEOUT = float(os.environ.get("ROUND_TIMEOUT_S", "60"))
MECHS = ["fedavg", "fedprox", "fedper", "adaptive", "confound", "scaffold", "agent"]
MU = {"fedavg": 0.0, "fedprox": 0.01, "fedper": 0.0, "adaptive": 0.01, "confound": 0.01, "scaffold": 0.0, "agent": 0.01}
PHASES = ("idle", "broadcast", "received", "training", "uploaded", "skipped", "dropped")


class State:
    def __init__(self):
        self.cv = threading.Condition(threading.RLock())
        self.hospitals = {}          # id -> dict(info, phase, bytes_up, bytes_down, last)
        self.task = None             # the open task (dict) or None
        self.task_seq = 0
        self.updates = {}
        self.runs = {}               # mechanism -> dict(acc, loss, history, cfg, done)
        self.current = None          # dict(mechanism, round, rounds, phase)
        self.queue = []
        self.stop = False
        self.log = deque(maxlen=80)
        self.say("server up; waiting for hospitals")

    def say(self, msg):
        self.log.append(f"{time.strftime('%H:%M:%S')}  {msg}")
        print(msg, flush=True)

    def snapshot(self):
        with self.cv:
            return dict(
                time=time.time(), expected=len(core.HOSPITALS), registered=len(self.hospitals),
                hospitals={h: {**v["info"], "phase": v["phase"], "bytes_up": v["bytes_up"], "bytes_down": v["bytes_down"],
                               "last": v["last"], "seen": time.time() - v["seen"]} for h, v in self.hospitals.items()},
                current=self.current, queue=list(self.queue), log=list(self.log),
                runs={m: dict(acc=r["acc"], loss=r["loss"], done=r["done"], cfg=r["cfg"], history=r["history"][-1:] if r["history"] else [])
                      for m, r in self.runs.items()})


S = State()


def set_phase(ids, phase):
    for h in ids:
        if h in S.hospitals:
            S.hospitals[h]["phase"] = phase


# ------------------------------------------------------------------ rounds
def run_mechanism(cfg):
    mech, rounds = cfg["mechanism"], cfg["rounds"]
    ids = list(core.HOSPITALS)
    sizes = {h: S.hospitals[h]["info"]["n"] for h in ids}
    params = core.init_params(seed=cfg.get("seed", 0))
    c_glob = core.zeros_like_params()
    agent = CoordinationAgent(sizes, gain=cfg.get("gain", 0.5), participation=cfg.get("participation", 1.0), seed=cfg.get("seed", 0)) \
        if mech == "agent" else None
    Xte, yte = core.make_test_set()
    run = S.runs[mech] = dict(acc=[], loss=[], history=[], cfg=cfg, done=False)
    for h in ids:
        S.hospitals[h].update(bytes_up=0, bytes_down=0, last={})
    S.say(f"=== {mech}: {rounds} rounds, {cfg['epochs']} local epochs, lr {cfg['lr']}, mu {MU[mech]} ===")

    for r in range(1, rounds + 1):
        if S.stop:
            break
        t_round = time.time()
        plan = agent.plan_round(r) if agent else None
        selected = plan.selected if plan else ids
        with S.cv:
            S.updates = {}
            S.task_seq += 1
            task = dict(task_id=S.task_seq, round=r, mechanism=mech, selected=selected, epochs=cfg["epochs"], lr=cfg["lr"],
                        mu=MU[mech], params=core.pack(params), c=core.pack(c_glob) if mech == "scaffold" else None)
            S.task = task
            S.current = dict(mechanism=mech, round=r, rounds=rounds, phase="broadcast", task_id=S.task_seq)
            set_phase(selected, "broadcast")
            set_phase([h for h in ids if h not in selected], "skipped")
            S.cv.notify_all()
            deadline = time.time() + ROUND_TIMEOUT
            while len(S.updates) < len(selected) and time.time() < deadline and not S.stop:
                S.cv.wait(timeout=0.2)
            got = dict(S.updates)
            S.task = None                                   # close the task: late uploads are rejected
            set_phase([h for h in selected if h not in got], "dropped")
            S.current["phase"] = "aggregate"
        if not got:
            S.say(f"round {r}: no updates received, skipping")
            continue

        # ---- aggregate
        weights, items = {}, []
        for h, u in got.items():
            w = core.agg_weight(mech, sizes[h], u, plan.weights[h] if plan else None)
            weights[h] = w
            items.append((core.unpack(u["params"], core.BACKBONE if mech == "fedper" else None), w))
        if mech == "fedper":
            avg = core.weighted_average([({i: p[k] for k, i in enumerate(core.BACKBONE)}, w) for p, w in items], core.BACKBONE)
        else:
            avg = core.weighted_average([({i: p[i] for i in range(4)}, w) for p, w in items])
        for i, v in avg.items():
            params[i] = v
        if mech == "scaffold":
            deltas = [core.unpack(u["c_delta"]) for u in got.values()]
            for i in range(4):
                c_glob[i] = c_glob[i] + (len(got) / len(ids)) * np.mean([d[i] for d in deltas], axis=0)
        if agent:
            agent.observe(r, weights)

        # ---- evaluate
        if mech == "fedper":
            acc = float(np.mean([u["personal_acc"] for u in got.values()]))
            loss = None
        else:
            loss, acc = core.evaluate(params, Xte, yte)
            if not np.isfinite(loss):
                loss = None
        tot = sum(weights.values())
        shares = {h: weights.get(h, 0.0) / tot for h in ids}
        clients = {h: {k: u.get(k) for k in ("train_loss", "val_acc", "dampening", "score", "personal_acc", "train_ms", "steps")}
                   | {"weight": weights[h], "share": shares[h]} for h, u in got.items()}
        with S.cv:
            for h, c in clients.items():
                S.hospitals[h]["last"] = c
            run["acc"].append(acc * 100)
            run["loss"].append(loss)
            run["history"].append(dict(round=r, acc=acc * 100, loss=loss, shares=shares, clients=clients,
                                       boosts=plan.boosts if plan else None, selected=selected, seconds=time.time() - t_round))
        S.say(f"round {r}/{rounds} {mech}: acc {acc * 100:.1f}%" + (f" loss {loss:.3f}" if loss is not None else ""))
        time.sleep(cfg["delay_ms"] / 1000.0)
    with S.cv:
        run["done"] = True
        S.current = None
        set_phase(ids, "idle")


def coordinator():
    while True:
        with S.cv:
            while not S.queue or len(S.hospitals) < len(core.HOSPITALS):
                S.cv.wait(timeout=0.5)
            cfg = S.queue.pop(0)
            S.stop = False
        try:
            run_mechanism(cfg)
        except Exception as e:  # noqa: BLE001
            S.say(f"run aborted: {type(e).__name__}: {e}")
            with S.cv:
                S.current = None


# ------------------------------------------------------------------ http
def _clean(o):
    """JSON has no NaN/inf: a diverged model must show up as null, not break the response."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


class Handler(BaseHTTPRequestHandler):
    server_version = "FLLive/1.0"

    def log_message(self, *a):
        pass

    def _send(self, obj, code=200, ctype="application/json"):
        body = obj if isinstance(obj, (bytes, bytearray)) else json.dumps(_clean(obj), allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
        return len(body)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n) if n else b"{}"
        return json.loads(raw), n

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "dashboard.html"), "rb") as f:
                return self._send(f.read(), ctype="text/html; charset=utf-8")
        if u.path == "/api/state":
            return self._send(S.snapshot())
        if u.path == "/api/task":
            hid, after = q.get("id", ""), int(q.get("after", 0))
            with S.cv:
                if hid in S.hospitals:
                    S.hospitals[hid]["seen"] = time.time()
                end = time.time() + 20
                while not (S.task and S.task["task_id"] > after) and time.time() < end:
                    S.cv.wait(timeout=1.0)
                t = S.task
                if not (t and t["task_id"] > after):
                    return self._send({"wait": True})
                if hid in S.hospitals and hid in t["selected"]:
                    S.hospitals[hid]["phase"] = "received"
            n = self._send(t)
            with S.cv:
                if hid in S.hospitals:
                    S.hospitals[hid]["bytes_down"] += n
            return None
        return self._send({"error": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        body, nbytes = self._body()
        if u.path == "/api/register":
            with S.cv:
                new = body["id"] not in S.hospitals
                S.hospitals[body["id"]] = dict(info={k: body[k] for k in ("id", "label", "modality", "n", "classes")}, phase="idle",
                                               bytes_up=0, bytes_down=0, last={}, seen=time.time())
                S.cv.notify_all()
            if new:
                S.say(f"hospital registered: {body['label']} ({len(S.hospitals)}/{len(core.HOSPITALS)}), {body['n']} local images stay local")
            return self._send({"ok": True})
        if u.path == "/api/status":
            with S.cv:
                if S.task and body["task_id"] == S.task["task_id"] and body["id"] in S.hospitals:
                    S.hospitals[body["id"]]["phase"] = body["phase"]
            return self._send({"ok": True})
        if u.path == "/api/update":
            with S.cv:
                ok = bool(S.task) and body["task_id"] == S.task["task_id"] and body["id"] not in S.updates
                if ok:
                    S.updates[body["id"]] = body
                    S.hospitals[body["id"]]["phase"] = "uploaded"
                    S.hospitals[body["id"]]["bytes_up"] += nbytes
                    S.cv.notify_all()
            return self._send({"ok": ok})
        if u.path == "/api/start":
            mechs = body.get("mechanisms") or []
            bad = [m for m in mechs if m not in MECHS]
            if bad:
                return self._send({"error": f"unknown mechanism {bad}"}, 400)
            with S.cv:
                for m in mechs:
                    S.queue.append(dict(mechanism=m, rounds=int(body.get("rounds", 15)), epochs=int(body.get("epochs", 2)),
                                        lr=float(body.get("lr", 0.05)), delay_ms=int(body.get("delay_ms", 600)),
                                        participation=float(body.get("participation", 1.0)), gain=float(body.get("gain", 0.5)),
                                        seed=int(body.get("seed", 0))))
                S.cv.notify_all()
            return self._send({"queued": mechs})
        if u.path == "/api/stop":
            with S.cv:
                S.queue.clear()
                S.stop = True
                S.cv.notify_all()
            return self._send({"ok": True})
        if u.path == "/api/reset":
            with S.cv:
                S.queue.clear()
                S.stop = True
                S.runs.clear()
                S.cv.notify_all()
            return self._send({"ok": True})
        return self._send({"error": "not found"}, 404)


def main():
    threading.Thread(target=coordinator, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    srv.daemon_threads = True
    S.say(f"dashboard: http://localhost:{PORT}/")
    srv.serve_forever()


if __name__ == "__main__":
    main()
