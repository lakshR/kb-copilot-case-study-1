"""Failure injection so fallback behaviour can be demonstrated LIVE.
Targets: 'retriever', 'llm_small', 'llm_large'. Modes: None | 'error' | 'timeout'."""
import time

_STATE = {"retriever": None, "llm_small": None, "llm_large": None}


def set_fault(target, mode):
    assert target in _STATE and mode in (None, "error", "timeout")
    _STATE[target] = mode


def clear():
    for k in _STATE:
        _STATE[k] = None


def active():
    return {k: v for k, v in _STATE.items() if v}


def maybe_fail(target, timeout_s):
    mode = _STATE.get(target)
    if mode == "error":
        raise RuntimeError(f"[injected] {target} unavailable")
    if mode == "timeout":
        time.sleep(timeout_s + 0.3)  # exceeds the caller's deadline
