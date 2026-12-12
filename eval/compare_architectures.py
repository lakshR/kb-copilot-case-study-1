"""Architecture comparison (brief Section 2): dense vs BM25 vs hybrid vs hybrid+rerank,
all on the full answerable golden set, k=4. Writes eval/results/architecture_comparison.json"""
import json, sys
sys.path.insert(0, "src")
from kbcopilot import registry
from kbcopilot.retrieval import Index
from kbcopilot.evaluation import load_golden, retrieval_metrics, summarize_retrieval

common = registry.load_versions()["common"]
ix = Index(common)
items = load_golden("all")
K = 4
out = {}
for mode in ("dense", "bm25", "hybrid", "hybrid+rerank"):
    out[mode] = summarize_retrieval(retrieval_metrics(ix, mode, items, K))
json.dump(out, open("eval/results/architecture_comparison.json", "w"), indent=2)
kinds = ["ALL", "literal", "code_only", "paraphrase", "hard_paraphrase", "conflict", "restricted_l2"]
print(f"k={K}   metric = hit@{K} / recall@{K} / precision@{K} / MRR")
print(f"{'mode':15s}" + "".join(f"{k:>22s}" for k in kinds))
for mode, r in out.items():
    print(f"{mode:15s}" + "".join(f"{r[k]['hit']:.2f}/{r[k]['r']:.2f}/{r[k]['p']:.2f}/{r[k]['mrr']:.2f}".rjust(22) for k in kinds))
