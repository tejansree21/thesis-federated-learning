"""
Runs the live demo as local processes, repeats the runs quoted in Appendix A of the thesis, and saves the accuracy
curves to live_run_results.json so the appendix numbers can be audited (audit_v2_numbers.py reads this file).

  python save_results.py          (takes about 4 minutes; deterministic, so a rerun gives the same numbers)
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fl_core as core  # noqa: E402

PORT = 8795
MECHS = ["fedavg", "fedprox", "fedper", "adaptive", "confound", "scaffold", "agent"]


def api(path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def run_queue(mechs, **cfg):
    api("/api/reset", {})
    time.sleep(1.5)
    api("/api/start", dict(mechanisms=mechs, delay_ms=0, **cfg))
    t0 = time.time()
    while time.time() - t0 < 600:
        st = api("/api/state")
        if st["current"] is None and not st["queue"] and len(st["runs"]) == len(mechs) and all(r["done"] for r in st["runs"].values()):
            return {m: dict(acc=r["acc"], loss=r["loss"]) for m, r in st["runs"].items()}
        time.sleep(1.5)
    raise TimeoutError("runs did not finish")


def main():
    env = dict(os.environ, PORT=str(PORT), SERVER_URL=f"http://127.0.0.1:{PORT}", LATENCY_MS="0", PYTHONUNBUFFERED="1",
               PYTHONPATH=os.pathsep.join([HERE, os.path.join(HERE, "..", "fl")]))
    procs = [subprocess.Popen([sys.executable, "server.py"], cwd=HERE, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)]
    try:
        time.sleep(1.0)
        for hid in core.HOSPITALS:
            procs.append(subprocess.Popen([sys.executable, "hospital.py"], cwd=HERE, env=dict(env, HOSPITAL_ID=hid),
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        while api("/api/state")["registered"] < 8:
            time.sleep(0.5)
        out = {"default_lr_0.05_15_rounds": run_queue(MECHS, rounds=15, epochs=2, lr=0.05)}
        for lr in (0.5, 1.0):
            out[f"lr_{lr}_10_rounds"] = run_queue(["fedavg", "scaffold"], rounds=10, epochs=2, lr=lr)
        with open(os.path.join(HERE, "live_run_results.json"), "w") as f:
            json.dump(out, f, indent=1)
        print("wrote live_run_results.json")
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
