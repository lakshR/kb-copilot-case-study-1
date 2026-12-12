#!/usr/bin/env bash
# One command for the whole project.
#   ./run_all.sh            offline (no API key, no network needed after first model download)
#   ./run_all.sh --llm      same, but generation uses real Claude models (needs ANTHROPIC_API_KEY)
# Output is also saved to logs/run_all_<mode>.txt
set -euo pipefail
cd "$(dirname "$0")"

MODE=extractive
if [[ "${1:-}" == "--llm" ]]; then
  MODE=llm
  [[ -n "${ANTHROPIC_AUTH_TOKEN:-${ANTHROPIC_API_KEY:-}}" ]] || { echo "No Claude credentials: run  source ~/.bashrc  first"; exit 1; }
else
  unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN || true
  export HF_HUB_OFFLINE=1
fi

mkdir -p logs eval/results
OUT="logs/run_all_${MODE}.txt"
step() { printf '\n\n########## %s ##########\n' "$1"; }
quiet() { grep -v -i -E "loading weights|warning|unauthenticated" || true; }

{
  step "1/6 TESTS (offline tests)"
  python3 -I -m pytest -q tests 2>&1 | quiet | tail -3

  step "2/6 DEMO: two versions, live rollback, fallback, model router (8 self-checks)"
  python3 -I scripts/demo.py --gen "$MODE" --save "docs/demo_output_${MODE}.txt" 2>&1 | quiet \
    | sed -n '/SUMMARY/,$p'

  step "3/6 ARCHITECTURE COMPARISON (dense vs BM25 vs hybrid vs hybrid+rerank)"
  python3 -I eval/compare_architectures.py 2>&1 | quiet

  step "4/6 KPI EVALUATION, held-out test split, v1 vs v2 (gen=$MODE)"
  python3 -I eval/run_eval.py --gen "$MODE" --split test 2>&1 | quiet

  step "5/6 RED-TEAM (injection, access tiers, jailbreaks, stale docs)"
  python3 -I eval/redteam.py --gen "$MODE" 2>&1 | quiet | cut -c1-150

  step "6/6 DONE"
  echo "Active version: $(python3 -I scripts/kb.py version | tr -d '\n ' | cut -c1-60)"
  echo "Transcript: $OUT   Demo transcript: docs/demo_output_${MODE}.txt"
} 2>&1 | tee "$OUT"

rm -rf .pytest_cache scripts/__pycache__ src/kbcopilot/__pycache__ tests/__pycache__
