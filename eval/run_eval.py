"""End-to-end KPI evaluation for each pipeline version on the golden set.
  python eval/run_eval.py --gen extractive            # offline, no API calls
  python eval/run_eval.py --gen llm                    # real Claude models (needs ANTHROPIC_API_KEY)
Reports the held-out TEST split by default (thresholds were tuned on DEV only)."""
import argparse, json, sys
sys.path.insert(0, "src")
from kbcopilot.pipeline import Copilot
from kbcopilot.evaluation import load_golden, e2e_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--gen", default="extractive", choices=["extractive", "llm"])
ap.add_argument("--split", default="test", choices=["test", "dev", "all"])
ap.add_argument("--versions", default="v1,v2")
a = ap.parse_args()

cp = Copilot(gen=a.gen, log=False)
items = load_golden(a.split)
out = {}
for v in a.versions.split(","):
    cp.answer("warm-up query E-4102", "agent_l1", version=v)  # exclude one-off model load from latency
    res = [cp.answer(g["query"], g["role"], version=v) for g in items]
    out[v] = e2e_metrics(res, items, cp.index)
    out[v]["per_item"] = [dict(qid=g["qid"], kind=g["kind"], abstained=r["abstained"], conf=round(r["confidence"], 2),
                               cites=r["citations"], model=r["model"], ms=r["timings"]["total_ms"]) for g, r in zip(items, res)]
json.dump(out, open(f"eval/results/e2e_{a.gen}_{a.split}.json", "w"), indent=2)
keys = [k for k in out[a.versions.split(",")[0]] if k != "per_item"]
print(f"gen={a.gen} split={a.split} n={len(items)}")
print(f"{'KPI':36s}" + "".join(f"{v:>16s}" for v in out))
for k in keys:
    print(f"{k:36s}" + "".join(f"{str(out[v][k]):>16s}" if not isinstance(out[v][k], dict) else f"{json.dumps(out[v][k]):>16s}" for v in out))
