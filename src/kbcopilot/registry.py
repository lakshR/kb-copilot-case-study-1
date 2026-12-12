"""Pipeline version registry with atomic promote / rollback.
State lives in configs/active_version.json; every change is appended to
logs/version_history.jsonl (auditability)."""
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSIONS = ROOT / "configs/versions.json"
STATE = ROOT / "configs/active_version.json"
HISTORY = ROOT / "logs/version_history.jsonl"


def load_versions():
    return json.loads(VERSIONS.read_text())


def _write_state(state):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.replace(tmp, STATE)  # atomic


def state():
    if not STATE.exists():
        _write_state({"active": "v2", "previous": None})
    return json.loads(STATE.read_text())


def _log(event, **kw):
    HISTORY.parent.mkdir(exist_ok=True)
    with open(HISTORY, "a") as fh:
        fh.write(json.dumps(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), event=event, **kw)) + "\n")


def active():
    return state()["active"]


def promote(version):
    v = load_versions()["versions"]
    if version not in v:
        raise KeyError(version)
    s = state()
    if s["active"] == version:
        return s
    new = {"active": version, "previous": s["active"]}
    _write_state(new)
    _log("promote", **{"from": s["active"], "to": version})
    return new


def rollback():
    s = state()
    if not s.get("previous"):
        raise RuntimeError("nothing to roll back to")
    new = {"active": s["previous"], "previous": s["active"]}
    _write_state(new)
    _log("rollback", **{"from": s["active"], "to": s["previous"]})
    return new
