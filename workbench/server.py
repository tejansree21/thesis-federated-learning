"""fedplug workbench: a local web app. Binds to 127.0.0.1 only, requires a per-launch token, keeps every upload on this machine.

Run:  python server.py [--port 8765]      then open the URL it prints (it contains the token).
Uploads are untrusted: CSV text and .npz arrays only (never pickle), size-capped; training runs in a separate process.
"""
import argparse
import asyncio
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from wb import data as D  # noqa: E402
from wb import demos as DEMO  # noqa: E402
from wb import job as J  # noqa: E402
from wb import runner as R  # noqa: E402
from wb.report import render_report  # noqa: E402

SESS = os.path.join(HERE, "sessions")
STATIC = os.path.join(HERE, "static")
MAX_FILE = 300 * 1024 * 1024
MAX_WEIGHTS = 100 * 1024 * 1024
TOKEN = secrets.token_urlsafe(18)
PORT = 8765
PROCS = {}
SID = re.compile(r"^[0-9a-f]{16}$")
app = FastAPI(title="fedplug workbench", docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def guard(request: Request, call_next):
    host = request.headers.get("host", "")
    if host not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):          # blocks DNS-rebinding style access
        return JSONResponse({"error": "bad host"}, status_code=403)
    if request.url.path.startswith("/api/") and not hmac.compare_digest(request.headers.get("x-wb-token", ""), TOKEN):
        return JSONResponse({"error": "missing or wrong token; open the URL printed by the server"}, status_code=401)
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; script-src 'self'"
    return resp


def sdir(sid):
    if not SID.match(sid):
        raise HTTPException(400, "bad session id")
    p = os.path.join(SESS, sid)
    if not os.path.isdir(p):
        raise HTTPException(404, "no such session")
    return p


async def read_body(request, cap):
    chunks, n = [], 0
    async for c in request.stream():
        n += len(c)
        if n > cap:
            raise HTTPException(413, f"file larger than the {cap // (1024 * 1024)} MB cap")
        chunks.append(c)
    return b"".join(chunks)


def list_files(sd):
    fd = os.path.join(sd, "files")
    return [dict(name=f, bytes=os.path.getsize(os.path.join(fd, f))) for f in sorted(os.listdir(fd))] if os.path.isdir(fd) else []


def load_session_tables(sd, spec):
    fd = os.path.join(sd, "files")
    files = [(f, open(os.path.join(fd, f), "rb").read()) for f in sorted(os.listdir(fd))]
    return D.load_tables(files, site_col=spec.site_col)


def read_spec(body):
    s = body.get("spec", body)
    if not isinstance(s, dict) or not s.get("target"):
        raise HTTPException(400, "choose a target column first")
    for k in ("cat_cols", "drop_cols", "nuis_cols"):
        s[k] = [str(x) for x in s.get(k, [])][:100]
    s["target"], s["site_col"], s["group_col"] = str(s["target"]), str(s.get("site_col", "")), str(s.get("group_col", ""))
    return D.Spec.from_dict(s)


def clean_cfg(body, spec):
    c = body or {}
    def num(k, lo, hi, d, cast=float):
        try:
            return cast(min(max(cast(c.get(k, d)), lo), hi))
        except (TypeError, ValueError):
            return d
    cfg = dict(spec=spec.__dict__, model="linear" if c.get("model") == "linear" else "mlp", hidden=num("hidden", 2, 512, 64, int), batch=num("batch", 8, 512, 64, int),
               rounds=num("rounds", 2, 100, 30, int), epochs=num("epochs", 1, 10, 2, int), mu=num("mu", 0.0, 10.0, 0.01), lr=num("lr", 0.0001, 2.0, 0.05),
               seeds=num("seeds", 1, 10, 3, int), tune=bool(c.get("tune", True)), mechanisms=[m for m in c.get("mechanisms", []) if m in R.MECHANISMS] or None)
    return cfg


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/static/{name}")
async def static(name: str):
    p = os.path.join(STATIC, os.path.basename(name))
    if not os.path.isfile(p):
        raise HTTPException(404)
    return FileResponse(p)


@app.post("/api/session")
async def new_session():
    sid = secrets.token_hex(8)
    os.makedirs(os.path.join(SESS, sid, "files"))
    return dict(id=sid)


@app.get("/api/session/{sid}")
async def session_info(sid: str):
    sd = sdir(sid)
    return dict(id=sid, files=list_files(sd), weights=os.path.exists(os.path.join(sd, "weights.npz")), has_results=os.path.exists(os.path.join(sd, "results.json")))


@app.put("/api/session/{sid}/file")
async def put_file(sid: str, request: Request, name: str):
    sd = sdir(sid)
    if not name.lower().endswith(".csv"):
        raise HTTPException(400, "only .csv files are accepted")
    body = await read_body(request, MAX_FILE)
    safe = D.clean_name(re.sub(r"\.csv$", "", os.path.basename(name), flags=re.I), set()) + ".csv"
    try:
        D.read_csv_bytes(body[:2_000_000] if len(body) > 2_000_000 else body, safe)        # reject non-CSV early
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"not a readable CSV: {str(e)[:160]}")
    with open(os.path.join(sd, "files", safe), "wb") as f:
        f.write(body)
    return dict(files=list_files(sd))


@app.delete("/api/session/{sid}/file/{name}")
async def del_file(sid: str, name: str):
    sd = sdir(sid)
    p = os.path.join(sd, "files", os.path.basename(name))
    if os.path.isfile(p):
        os.remove(p)
    return dict(files=list_files(sd))


@app.put("/api/session/{sid}/weights")
async def put_weights(sid: str, request: Request):
    sd = sdir(sid)
    body = await read_body(request, MAX_WEIGHTS)
    p = os.path.join(sd, "weights.npz")
    with open(p + ".tmp", "wb") as f:
        f.write(body)
    try:
        with np.load(p + ".tmp", allow_pickle=False) as z:          # never unpickles; the context manager releases the file (Windows)
            names = list(z.files)
            shapes = {n: list(z[n].shape) for n in names}
            if not names or any(z[n].dtype.kind not in "fiu" for n in names):
                raise ValueError("every array must be numeric")
    except Exception as e:  # noqa: BLE001
        os.remove(p + ".tmp")
        raise HTTPException(400, f"not a safe .npz of numeric arrays: {str(e)[:160]}")
    os.replace(p + ".tmp", p)
    return dict(arrays=shapes)


@app.delete("/api/session/{sid}/weights")
async def del_weights(sid: str):
    p = os.path.join(sdir(sid), "weights.npz")
    if os.path.exists(p):
        os.remove(p)
    return dict(ok=True)


@app.get("/api/session/{sid}/columns")
async def columns(sid: str):
    sd = sdir(sid)
    fd = os.path.join(sd, "files")
    names = sorted(os.listdir(fd))
    if not names:
        return dict(columns=[], files=[])
    import pandas as pd
    df = pd.read_csv(os.path.join(fd, names[0]), nrows=2000, low_memory=False)
    cols = [dict(name=str(c), kind="number" if pd.api.types.is_numeric_dtype(df[c]) else "text", distinct=int(df[c].nunique())) for c in df.columns]
    return dict(columns=cols, files=list_files(sd))


@app.post("/api/session/{sid}/inspect")
async def inspect(sid: str, request: Request):
    sd = sdir(sid)
    body = await request.json()
    spec = read_spec(body)
    cfg = clean_cfg(body.get("config", {}), spec)

    def work():
        tables = load_session_tables(sd, spec)
        checks = D.contract_checks(tables, spec)
        out = dict(checks=checks, n_sites=len(tables), n_rows=sum(len(t) for t in tables.values()))
        if any(c["status"] == "fail" for c in checks):
            return out
        task = D.infer_task(tables, spec.target) if spec.task == "auto" else spec.task
        num, cat, excl = D.column_roles(tables, spec)
        out.update(task=task, roles=dict(numeric=num, categorical=cat, excluded=excl), profile=D.jsonable(D.profile(tables, spec)),
                   mechanisms=R.available(cfg["model"], task, bool(spec.nuis_cols)), mechanism_labels=R.MECHANISMS)
        prep = D.prepare(tables, spec)
        out["n_features"] = prep.d
        out["weights"] = dict(expected=[list(x) for x in R.expected_shapes(prep, cfg)], present=os.path.exists(os.path.join(sd, "weights.npz")))
        up = J.load_uploaded_weights(os.path.join(sd, "weights.npz"))
        if up is not None:
            ok, msg = R.check_weights(up, prep, cfg)
            out["weights"].update(ok=ok, message=msg)
        if body.get("estimate"):
            cfg["mechanisms"] = [m for m in (cfg["mechanisms"] or out["mechanisms"]) if m in out["mechanisms"]]
            out["estimate"] = J.estimate(prep, cfg)
        return out
    try:
        return await asyncio.to_thread(work)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/session/{sid}/run")
async def run(sid: str, request: Request):
    sd = sdir(sid)
    p = PROCS.get(sid)
    if p and p.poll() is None:
        raise HTTPException(409, "a run is already in progress for this session")
    body = await request.json()
    spec = read_spec(body)
    cfg = clean_cfg(body.get("config", {}), spec)
    json.dump(cfg, open(os.path.join(sd, "config.json"), "w"))
    for f in ("results.json",):
        if os.path.exists(os.path.join(sd, f)):
            os.remove(os.path.join(sd, f))
    shutil.rmtree(os.path.join(sd, "job"), ignore_errors=True)
    os.makedirs(os.path.join(sd, "job"))
    log = open(os.path.join(sd, "job", "log.txt"), "w")
    PROCS[sid] = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "wb.job_main", sd], cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    return dict(started=True)


@app.get("/api/session/{sid}/status")
async def status(sid: str):
    sd = sdir(sid)
    p = PROCS.get(sid)
    prog = {}
    pp = os.path.join(sd, "job", "progress.json")
    if os.path.exists(pp):
        try:
            prog = json.load(open(pp))
        except Exception:  # noqa: BLE001
            prog = {}
    alive = bool(p and p.poll() is None)
    if prog.get("status") == "running" and not alive and sid in PROCS:
        prog.update(status="error", message="the run process stopped unexpectedly (see job/log.txt in the session folder)")
    return dict(prog, alive=alive, has_results=os.path.exists(os.path.join(sd, "results.json")))


@app.post("/api/session/{sid}/stop")
async def stop(sid: str):
    sdir(sid)
    p = PROCS.get(sid)
    if p and p.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        else:
            p.terminate()
    pp = os.path.join(SESS, sid, "job", "progress.json")
    if os.path.exists(pp):
        cur = json.load(open(pp))
        cur.update(status="stopped", message="Stopped by you")
        json.dump(cur, open(pp, "w"))
    return dict(ok=True)


@app.get("/api/session/{sid}/results")
async def results(sid: str):
    p = os.path.join(sdir(sid), "results.json")
    if not os.path.exists(p):
        raise HTTPException(404, "no results yet")
    return Response(open(p, "rb").read(), media_type="application/json")


@app.get("/api/session/{sid}/report")
async def report(sid: str):
    p = os.path.join(sdir(sid), "results.json")
    if not os.path.exists(p):
        raise HTTPException(404, "no results yet")
    html = render_report(json.load(open(p)))
    return Response(html, media_type="text/html", headers={"Content-Disposition": "attachment; filename=fedplug_report.html"})


@app.delete("/api/session/{sid}")
async def delete_session(sid: str):
    sd = sdir(sid)
    p = PROCS.pop(sid, None)
    if p and p.poll() is None:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True) if os.name == "nt" else p.terminate()
    shutil.rmtree(sd, ignore_errors=True)
    return dict(deleted=True)


@app.get("/api/demos")
async def demos():
    return [dict(id=k, title=v["title"], available=(k != "cms" or os.path.exists(DEMO.CMS_RAW))) for k, v in DEMO.DEMOS.items()]


@app.post("/api/session/{sid}/demo/{name}")
async def load_demo(sid: str, name: str):
    sd = sdir(sid)
    if name not in DEMO.DEMOS:
        raise HTTPException(404, "unknown demo")
    built = await asyncio.to_thread(DEMO.DEMOS[name]["build"])
    if built is None:
        raise HTTPException(404, "that demo needs data that is not on this machine (run cms/download_cms.py)")
    files, suggested = built
    fd = os.path.join(sd, "files")
    for f in os.listdir(fd):
        os.remove(os.path.join(fd, f))
    for n, df in files.items():
        df.to_csv(os.path.join(fd, n), index=False)
    return dict(files=list_files(sd), suggested=suggested)


def main():
    global PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    PORT = a.port
    os.makedirs(SESS, exist_ok=True)
    import uvicorn
    print(f"\n  fedplug workbench: http://127.0.0.1:{PORT}/#{TOKEN}\n  (local only; uploads stay in {SESS})\n", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
