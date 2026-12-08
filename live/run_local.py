"""
Run the live demo WITHOUT Docker: one server process + eight hospital processes on this machine, talking over real
HTTP on localhost. Same code the containers run. Ctrl+C stops everything.

  python run_local.py [--port 8080] [--latency-ms 0]
"""
import argparse
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fl_core as core  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--latency-ms", type=float, default=0)
    args = ap.parse_args()
    env = dict(os.environ, PORT=str(args.port), SERVER_URL=f"http://127.0.0.1:{args.port}",
               LATENCY_MS=str(args.latency_ms), PYTHONUNBUFFERED="1",
               PYTHONPATH=os.pathsep.join([HERE, os.path.join(HERE, "..", "fl")]))
    procs = [subprocess.Popen([sys.executable, "server.py"], cwd=HERE, env=env)]
    time.sleep(1.0)
    for hid in core.HOSPITALS:
        procs.append(subprocess.Popen([sys.executable, "hospital.py"], cwd=HERE, env=dict(env, HOSPITAL_ID=hid)))
    print(f"\n>>> dashboard: http://localhost:{args.port}/   (Ctrl+C to stop)\n", flush=True)

    def stop(*_):
        for p in procs:
            p.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    while True:
        if procs[0].poll() is not None:
            stop()
        time.sleep(1)


if __name__ == "__main__":
    main()
