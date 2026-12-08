"""Security and API tests for the local server: token, host check, upload hygiene, session isolation."""
import io
import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import server as S  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "SESS", str(tmp_path / "sessions"))
    os.makedirs(S.SESS)
    S.PORT = 8765
    c = TestClient(S.app, base_url="http://127.0.0.1:8765")
    c.headers.update({"x-wb-token": S.TOKEN})
    return c


def new(c):
    return c.post("/api/session").json()["id"]


def test_api_needs_the_token_and_the_right_host(client):
    assert client.get("/", headers={"x-wb-token": ""}).status_code == 200          # static shell has no data
    assert client.post("/api/session", headers={"x-wb-token": "wrong"}).status_code == 401
    assert client.post("/api/session", headers={"x-wb-token": ""}).status_code == 401
    assert client.post("/api/session", headers={"host": "evil.example.com"}).status_code == 403
    assert client.post("/api/session").status_code == 200


def test_session_ids_are_validated_and_isolated(client):
    assert client.get("/api/session/../../etc").status_code in (400, 404)
    assert client.get("/api/session/zzzz").status_code == 400
    a, b = new(client), new(client)
    client.put(f"/api/session/{a}/file?name=a.csv", content=b"x,y\n1,2\n3,4\n")
    assert client.get(f"/api/session/{b}").json()["files"] == []
    assert [f["name"] for f in client.get(f"/api/session/{a}").json()["files"]] == ["a.csv"]


def test_upload_rejects_non_csv_and_sanitises_names(client):
    sid = new(client)
    assert client.put(f"/api/session/{sid}/file?name=evil.exe", content=b"x").status_code == 400
    r = client.put(f"/api/session/{sid}/file?name=..%2F..%2Fescape.csv", content=b"a,b\n1,2\n")
    assert r.status_code == 200 and all(".." not in f["name"] and "/" not in f["name"] for f in r.json()["files"])
    assert not os.path.exists(os.path.join(S.SESS, "escape.csv"))
    assert client.put(f"/api/session/{sid}/file?name=bad.csv", content=b"\x00\x01\x02binary\xff").status_code in (200, 400)


def test_weights_must_be_a_pickle_free_numeric_npz(client):
    sid = new(client)
    ok = io.BytesIO()
    np.savez(ok, w0=np.zeros((3, 2)), w1=np.zeros(2))
    assert client.put(f"/api/session/{sid}/weights", content=ok.getvalue()).status_code == 200
    obj = io.BytesIO()
    np.savez(obj, w0=np.array([{"a": 1}], dtype=object))                       # would need pickle to load
    r = client.put(f"/api/session/{sid}/weights", content=obj.getvalue())
    assert r.status_code == 400
    assert client.put(f"/api/session/{sid}/weights", content=b"not an npz").status_code == 400


def test_delete_session_removes_the_files(client):
    sid = new(client)
    client.put(f"/api/session/{sid}/file?name=a.csv", content=b"x,y\n1,2\n")
    assert os.path.isdir(os.path.join(S.SESS, sid))
    assert client.delete(f"/api/session/{sid}").status_code == 200
    assert not os.path.exists(os.path.join(S.SESS, sid))


def test_inspect_reports_a_schema_failure_and_run_config_is_clamped(client):
    sid = new(client)
    client.put(f"/api/session/{sid}/file?name=s1.csv", content=b"a,b,y\n1,2,0\n3,4,1\n5,6,0\n")
    client.put(f"/api/session/{sid}/file?name=s2.csv", content=b"a,y\n1,0\n2,1\n3,0\n")
    r = client.post(f"/api/session/{sid}/inspect", json={"spec": {"target": "y"}})
    assert r.status_code == 200 and any(c["status"] == "fail" for c in r.json()["checks"])
    cfg = S.clean_cfg({"rounds": 10 ** 6, "seeds": 999, "hidden": 10 ** 9, "mechanisms": ["fedavg", "rm -rf"]}, S.D.Spec(target="y"))
    assert cfg["rounds"] == 100 and cfg["seeds"] == 10 and cfg["hidden"] == 512 and cfg["mechanisms"] == ["fedavg"]
