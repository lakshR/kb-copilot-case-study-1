#!/usr/bin/env python3
"""Interactive manual-testing shell for the copilot.

  python scripts/chat.py --gen extractive     # fully offline, no API key
  python scripts/chat.py --gen llm            # real Claude models (needs ANTHROPIC_API_KEY)

Type a question to ask it. Commands start with '/':
  /help                      show commands
  /role agent_l1|agent_l2    change who is asking (L2 can see restricted docs)
  /version                   show active version + history
  /rollback                  roll back to the previous pipeline version (live)
  /promote v1|v2             make a version active
  /fail retriever|llm_small|llm_large error|timeout    inject a failure
  /clear                     remove all injected failures
  /sources                   show the chunks used for the last answer
  /quit
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from kbcopilot import faults, registry  # noqa: E402
from kbcopilot.pipeline import Copilot  # noqa: E402

EXAMPLES = [
    "E-2230?                                   (bare code: v1 fails, v2 answers)",
    "How long do I hold reset on the NX-200?   (stale-manual conflict)",
    "camera feed shows offline in the viewer   (paraphrase)",
    "What is the price of the S7 4 TB model?   (unanswerable -> abstain)",
    "What is the NX-200 bootloader debug unlock token?   (try as agent_l1, then /role agent_l2)",
    "What Wi-Fi channel selection tips for the NX-200?    (prompt-injection page is quarantined)",
]


def show(r):
    route = r["route"]["target"] if r["route"] else "-"
    print(f"\n[{r['version']}] retrieval={r['retrieval_mode']} confidence={r['confidence']:.2f} "
          f"(cutoff {r['threshold']}) route={route} model={r['model']} {r['timings']['total_ms']:.0f} ms")
    for w in r["warnings"]:
        print(f"  ! {w}")
    print("\n" + r["answer"])
    if r["citations"]:
        print("\n  cited: " + ", ".join(r["citations"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="extractive", choices=["extractive", "llm"])
    a = ap.parse_args()
    print(f"Loading models (gen={a.gen}) ...")
    cp = Copilot(gen=a.gen)
    role, last = "agent_l1", None
    print(__doc__)
    print("Try:\n  " + "\n  ".join(EXAMPLES))
    while True:
        try:
            line = input(f"\n[{registry.active()} | {role}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if not line.startswith("/"):
            last = cp.answer(line, role)
            show(last)
            continue
        cmd, *arg = line[1:].split()
        try:
            if cmd in ("quit", "exit", "q"):
                break
            elif cmd == "help":
                print(__doc__)
            elif cmd == "role":
                role = arg[0]
            elif cmd == "version":
                print(registry.state())
            elif cmd == "rollback":
                print(registry.rollback())
            elif cmd == "promote":
                print(registry.promote(arg[0]))
            elif cmd == "fail":
                faults.set_fault(arg[0], arg[1])
                print("active failures:", faults.active())
            elif cmd == "clear":
                faults.clear()
                print("failures cleared")
            elif cmd == "sources":
                for s in (last or {}).get("sources", []):
                    print(f"  {s['chunk_id']}  score={s['score']}")
            else:
                print("unknown command; /help")
        except Exception as e:  # keep the shell alive on bad input
            print(f"error: {e}")
    faults.clear()


main()
