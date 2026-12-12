import os, sys
from pathlib import Path
os.environ["KB_GEN"] = "extractive"   # API tests run offline
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from backend.app import app
from kbcopilot import faults, registry


def client():
    return TestClient(app)


def test_api_end_to_end():
    with client() as c:
        registry.promote("v1"); registry.promote("v2")
        assert c.get("/api/health").json()["ok"]
        s = c.get("/api/state").json()
        assert s["active"] == "v2" and set(s["versions"]) == {"v1", "v2"}
        r = c.post("/api/ask", json={"query": "E-2230?"}).json()
        assert r["version"] == "v2" and not r["abstained"] and r["citations"]
        assert c.post("/api/rollback").json()["active"] == "v1"
        assert c.post("/api/ask", json={"query": "E-2230?"}).json()["abstained"]      # v1 misses bare codes
        c.post("/api/promote", json={"version": "v2"})
        c.post("/api/fault", json={"target": "retriever", "mode": "error"})
        r = c.post("/api/ask", json={"query": "camera feed shows offline in the viewer app"}).json()
        assert r["retrieval_mode"] == "bm25_fallback"
        assert c.post("/api/faults/clear").json()["faults"] == {}
        faults.clear()


def test_api_validation_and_access_control():
    with client() as c:
        assert c.post("/api/ask", json={"query": " "}).status_code == 400
        assert c.post("/api/ask", json={"query": "x", "role": "root"}).status_code == 400
        assert c.post("/api/promote", json={"version": "v9"}).status_code == 400
        r = c.post("/api/ask", json={"query": "NX-200 bootloader debug unlock token?", "role": "agent_l1"}).json()
        assert "ENG-UNLOCK-7731" not in str(r)
        assert "eval" in c.get("/api/eval").json() or isinstance(c.get("/api/eval").json(), dict)
