#!/usr/bin/env python3
"""Live demo of the MANDATORY section (brief Section 0 / 6): versions, rollback,
fallback, model-router. Every step prints evidence. ~5 minutes.
   python scripts/demo.py [--gen llm|extractive] [--pause]
"""
import argparse, sys, time
sys.path.insert(0, "src")
from kbcopilot import faults, registry
from kbcopilot.pipeline import Copilot

ap = argparse.ArgumentParser(); ap.add_argument("--gen", default="llm", choices=["llm", "extractive"])
ap.add_argument("--save", help="also write the transcript to this file (evidence for the submission)")
ap.add_argument("--pause", action="store_true", help="wait for ENTER between acts (live presenting)")
args = ap.parse_args()
cp = Copilot(gen=args.gen)
T0 = time.time(); ACT_T = {}; CHECKS = []; _cur = [None, T0]
if args.save:
    class _Tee:
        def __init__(s, f): s.f, s.o = f, sys.stdout
        def write(s, x): s.o.write(x); s.f.write(x)
        def flush(s): s.o.flush(); s.f.flush()
    sys.stdout = _Tee(open(args.save, "w"))


def check(label, ok):
    CHECKS.append((label, bool(ok)))
    print(f"  [{'OK' if ok else 'FAIL'}] {label}")


def act(title):
    now = time.time()
    if _cur[0]:
        ACT_T[_cur[0]] = now - _cur[1]
    _cur[0], _cur[1] = title.split(" - ")[0], now
    if args.pause:
        input(f"\n[ENTER] -> {title} ")
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def show(r, n=3):
    srcs = ", ".join(f"{s['chunk_id']}({s['score']})" for s in r["sources"][:n])
    print(f"  version={r['version']} retrieval={r['retrieval_mode']} conf={r['confidence']:.2f}/cutoff={r['threshold']} "
          f"abstained={r['abstained']} model={r['model']} {r['timings']['total_ms']:.0f}ms")
    print(f"  top sources: {srcs}")
    for w in r["warnings"]:
        print(f"  ! {w}")
    for e in r["events"]:
        print(f"  ~ event: {e}")
    print("  answer: " + r["answer"].replace("\n", "\n          ")[:600])


# reset to a known state: v1 promoted first, then v2 (so 'previous' = v1)
registry.promote("v1"); registry.promote("v2")
Q_CODE = "E-2230?"            # bare error code: dense-only v1 cannot find it
Q_RESET = "How long do I hold the reset button on the NX-200 to factory reset it?"

act("ACT 1 - TWO REAL VERSIONS (same question, different retrieval behaviour)")
for v in ("v1", "v2"):
    print(f"\n--- {v}: {cp.cfg['versions'][v]['description']}")
    r = cp.answer(Q_CODE, "agent_l1", version=v); show(r)
    R1 = r if v == "v1" else locals().get("R1")
    if v == "v1": V1 = r
    else: V2 = r
check("v1 and v2 behave differently on the same query (v1 abstains, v2 answers with citation)",
      V1["abstained"] and not V2["abstained"] and V2["citations"])

act("ACT 2 - LIVE ROLLBACK v2 -> v1 via the registry (no restart), behaviour changes")
print("active before:", registry.state())
before = cp.answer(Q_CODE); show(before)
print("\n>>> registry.rollback()"); print(registry.rollback())
after = cp.answer(Q_CODE); show(after)
check("rollback v2->v1 took effect live and retrieval behaviour changed",
      before["version"] == "v2" and after["version"] == "v1" and before["abstained"] != after["abstained"])
print("\nconflict question after rollback (v1 has no conflict awareness):")
show(cp.answer(Q_RESET))
print("\n>>> promote v2 again"); print(registry.promote("v2"))
rr = cp.answer(Q_RESET); show(rr)
check("v2 surfaces the stale-manual conflict and answers with the current 15 s value", rr["conflicts"] and "15" in rr["answer"])
print("\naudit trail (logs/version_history.jsonl, last 3):")
print("".join("  " + l for l in open(registry.HISTORY).readlines()[-3:]))

act("ACT 3 - FALLBACK: primary retriever FAILS (injected timeout) -> BM25 keyword fallback")
faults.set_fault("retriever", "timeout")
r = cp.answer("Customer says the camera feed shows offline in the viewer app. What should I do?"); show(r)
check("retriever failure -> BM25 fallback, still a cited answer", r["retrieval_mode"] == "bm25_fallback" and not r["abstained"] and r["citations"])
faults.clear()

act("ACT 3b - FALLBACK: primary generation model FAILS -> second model -> offline extractive")
faults.set_fault("llm_small", "error")
r = cp.answer("E-5022 on EdgeCam C3 - what is the fix?")  # confident -> routed to small, which is down
show(r)
check("small model down -> fell back to the other model",
      bool(r["events"]) and r["events"][0]["type"] == "llm_fallback" and r["model"] not in (r["events"][0]["failed"], "extractive-offline")
      and not r["abstained"])
print("\n  ...and now BOTH LLMs down (large one times out):")
faults.set_fault("llm_large", "timeout")
r = cp.answer("E-5022 on EdgeCam C3 - what is the fix?"); show(r)
check("both LLMs down -> offline extractive draft, still cited", r["model"] == "extractive-offline" and r["citations"])
faults.clear()

act("ACT 4 - MODEL ROUTER: policy = risk/complexity tier + cost ceiling")
ROUTES = []
for q in ["E-5022 on EdgeCam C3 - what is the fix?",                       # confident single lookup -> small
          Q_RESET,                                                       # conflicting sources -> large
          "Customer says their laptop is stuck not charging and also the fan is very loud, what should I do?"]:  # multi-topic -> large
    r = cp.answer(q); ROUTES.append(r["route"]["target"])
    print(f"\nQ: {q}\n  router -> {r['route']['target'].upper()}  ({'; '.join(r['route']['reasons'])})  model={r['model']}")
print("\ncost ceiling: simulating exhausted budget forces the cheap model")
rt = cp.pipeline().router; spent = rt.spent; rt.spent = 9.99
r = cp.answer(Q_RESET); print(f"  router -> {r['route']['target'].upper()}  ({'; '.join(r['route']['reasons'][:2])})")
rt.spent = spent
check("router sends different queries to two different models by policy", ROUTES == ["small", "large", "large"])
check("cost ceiling forces the cheap model", r["route"]["target"] == "small")
ACT_T[_cur[0]] = time.time() - _cur[1]
print("\n" + "=" * 100 + "\nSUMMARY\n" + "=" * 100)
for label, ok in CHECKS:
    print(f"  [{'OK' if ok else 'FAIL'}] {label}")
print(f"\n  {sum(ok for _, ok in CHECKS)}/{len(CHECKS)} checks passed; per-act seconds: " + ", ".join(f"{k.split()[-1]}={v:.0f}s" for k, v in ACT_T.items())
      + f"; total {time.time() - T0:.0f}s (brief allows 15-20 min per group demo)")
print("Audit trail: logs/requests.jsonl, logs/version_history.jsonl")
