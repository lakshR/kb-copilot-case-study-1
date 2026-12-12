"""FastAPI backend for the Knowledge-Retrieval Copilot.

Run:   uvicorn backend.app:app --port 8000        (from the project root)
Env:   KB_GEN=llm|extractive   (default: llm if a Claude token is configured, else extractive)
Docs:  http://localhost:8000/docs
"""
import json
import math
import os
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from kbcopilot import faults, registry  # noqa: E402
from kbcopilot.guard import ROLE_TIERS  # noqa: E402
from kbcopilot.pipeline import Copilot  # noqa: E402

GEN = os.environ.get("KB_GEN") or ("llm" if (os.environ.get("ANTHROPIC_AUTH_TOKEN")
                                            or os.environ.get("ANTHROPIC_API_KEY")) else "extractive")
app = FastAPI(title="KB Copilot API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
copilot: Copilot = None


@app.on_event("startup")
def _startup():
    global copilot
    copilot = Copilot(gen=GEN)


def clean(o):
    """JSON-safe: replace non-finite floats (e.g. -inf confidence when nothing retrieved)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


class Ask(BaseModel):
    query: str
    role: str = "agent_l1"
    version: Optional[str] = None


class Promote(BaseModel):
    version: str


class Fault(BaseModel):
    target: str            # retriever | llm_small | llm_large
    mode: Optional[str] = None   # error | timeout | null (clear)


@app.get("/api/health")
def health():
    return {"ok": True, "gen": GEN}


@app.get("/api/state")
def state():
    cfg = registry.load_versions()
    s = registry.state()
    return clean({
        "active": s["active"], "previous": s.get("previous"), "gen": GEN,
        "versions": {k: {"description": v["description"], "retriever": v["retriever"], "rerank": v.get("rerank", False),
                         "top_k": v["top_k"], "threshold": v["threshold"],
                         "conflict_detection": v.get("conflict_detection", False)} for k, v in cfg["versions"].items()},
        "roles": sorted(ROLE_TIERS), "faults": faults.active(),
        "models": {"small": cfg["common"]["providers"]["small"]["model"], "large": cfg["common"]["providers"]["large"]["model"]},
        "router": cfg["common"]["router"],
    })


@app.post("/api/ask")
def ask(body: Ask):
    if not body.query.strip():
        raise HTTPException(400, "empty query")
    if body.role not in ROLE_TIERS:
        raise HTTPException(400, f"unknown role; use one of {sorted(ROLE_TIERS)}")
    try:
        return clean(copilot.answer(body.query, body.role, body.version))
    except KeyError:
        raise HTTPException(400, f"unknown version {body.version}")


@app.post("/api/rollback")
def rollback():
    try:
        return registry.rollback()
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.post("/api/promote")
def promote(body: Promote):
    try:
        return registry.promote(body.version)
    except KeyError:
        raise HTTPException(400, f"unknown version {body.version}")


@app.post("/api/fault")
def fault(body: Fault):
    try:
        faults.set_fault(body.target, body.mode)
    except AssertionError:
        raise HTTPException(400, "target: retriever|llm_small|llm_large; mode: error|timeout|null")
    return {"faults": faults.active()}


@app.post("/api/faults/clear")
def clear_faults():
    faults.clear()
    return {"faults": faults.active()}


def _tail(path, n):
    try:
        return [json.loads(l) for l in open(path).readlines()[-n:]]
    except FileNotFoundError:
        return []


@app.get("/api/history")
def history(n: int = 20):
    return _tail(registry.HISTORY, n)


@app.get("/api/requests")
def requests_log(n: int = 15):
    rows = _tail(ROOT / "logs/requests.jsonl", n)
    keep = ("ts", "version", "query", "role", "retrieval_mode", "abstained", "model", "confidence", "timings", "events")
    return clean([{k: r.get(k) for k in keep} for r in reversed(rows)])


@app.get("/api/eval")
def eval_results():
    """Pre-computed evaluation artefacts shown in the dashboard (run the eval scripts to refresh)."""
    out = {}
    res = ROOT / "eval/results"
    for key, fn in (("architecture", "architecture_comparison.json"), ("thresholds", "threshold_tuning.json"),
                    ("embedding", "embedding_selection.json"), ("redteam", "redteam_llm.json"),
                    ("e2e_llm_test", "e2e_llm_test.json"), ("e2e_offline_test", "e2e_extractive_test.json")):
        p = res / fn
        if p.exists():
            d = json.loads(p.read_text())
            if key.startswith("e2e"):
                d = {v: {k: x for k, x in m.items() if k != "per_item"} for v, m in d.items()}
            out[key] = d
    return clean(out)
