"""Embedding model selection (brief Section 2): judged on OUR golden set, split by
the source type of the relevant document (short tickets vs long manual passages)."""
import json, sys
import numpy as np
sys.path.insert(0, "src")
from kbcopilot import registry
from kbcopilot.retrieval import Index
from kbcopilot.evaluation import load_golden

common = registry.load_versions()["common"]
items = [g for g in load_golden("all") if g["answerable"] and g["role"] == "agent_l1"]
MODELS = ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]
out = {}
for m in MODELS:
    ix = Index(common, embedding_model=m)
    res = {"ticket": [], "manual": [], "wiki": []}
    lat = []
    import time
    for g in items:
        t = time.perf_counter(); hits = ix.dense(g["query"], g["role"], 20); lat.append((time.perf_counter() - t) * 1000)
        for st in res:
            rel = [d for d in g["relevant_docs"] if d.startswith({"ticket": "TKT", "manual": "MAN", "wiki": "WIKI"}[st])]
            if not rel:
                continue
            rank = next((r + 1 for r, (i, _) in enumerate(hits) if ix.chunks[i]["doc_id"] in rel), None)
            res[st].append(1 / rank if rank else 0.0)
    out[m] = {st: dict(mrr=round(float(np.mean(v)), 3), n=len(v)) for st, v in res.items()}
    out[m]["dim"] = int(ix.emb.shape[1]); out[m]["query_ms_p50"] = round(float(np.median(lat)), 1)
json.dump(out, open("eval/results/embedding_selection.json", "w"), indent=2)
print(f"{'model':42s}{'ticket MRR':>12s}{'manual MRR':>12s}{'wiki MRR':>10s}{'dim':>6s}{'ms':>7s}")
for m, r in out.items():
    print(f"{m:42s}{r['ticket']['mrr']:>12.3f}{r['manual']['mrr']:>12.3f}{r['wiki']['mrr']:>10.3f}{r['dim']:>6d}{r['query_ms_p50']:>7.1f}")

# second view: does the choice still matter once BM25 fusion + cross-encoder re-rank are on top?
from kbcopilot.evaluation import retrieval_metrics, summarize_retrieval
full = {}
for m in MODELS:
    ix = Index(common, embedding_model=m)
    full[m] = summarize_retrieval(retrieval_metrics(ix, "hybrid+rerank", load_golden("all"), 4))["ALL"]
out["_hybrid_rerank_ALL"] = full
json.dump(out, open("eval/results/embedding_selection.json", "w"), indent=2)
print("\nfull v2 pipeline (hybrid+rerank, k=4), ALL answerable:")
for m, r in full.items():
    print(f"{m:42s} hit={r['hit']:.3f} recall={r['r']:.3f} precision={r['p']:.3f} MRR={r['mrr']:.3f}")
