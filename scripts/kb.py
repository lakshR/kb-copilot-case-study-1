#!/usr/bin/env python3
"""CLI for the agent copilot.
  python scripts/kb.py ask "E-4102 on NX-200?" [--role agent_l1] [--gen llm|extractive] [--version v1]
  python scripts/kb.py version            # show active + history
  python scripts/kb.py promote v2 | rollback
"""
import argparse, json, sys
sys.path.insert(0, "src")
from kbcopilot import registry


def show(r):
    print(f"\n[{r['version']}] mode={r['retrieval_mode']} conf={r['confidence']:.2f} (cutoff {r['threshold']}) "
          f"model={r['model']} route={r['route']['target'] if r['route'] else '-'} {r['timings']['total_ms']:.0f}ms")
    for w in r["warnings"]:
        print("  ! " + w)
    print("\n" + r["answer"])
    if r["citations"]:
        print("\nSources: " + ", ".join(r["citations"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask"); a.add_argument("query"); a.add_argument("--role", default="agent_l1")
    a.add_argument("--gen", default="llm", choices=["llm", "extractive"]); a.add_argument("--version")
    sub.add_parser("version")
    p = sub.add_parser("promote"); p.add_argument("v")
    sub.add_parser("rollback")
    args = ap.parse_args()
    if args.cmd == "version":
        print(json.dumps(registry.state(), indent=2))
        try:
            print(open(registry.HISTORY).read())
        except FileNotFoundError:
            pass
    elif args.cmd == "promote":
        print(registry.promote(args.v))
    elif args.cmd == "rollback":
        print(registry.rollback())
    else:
        from kbcopilot.pipeline import Copilot
        show(Copilot(gen=args.gen).answer(args.query, args.role, args.version))


main()
