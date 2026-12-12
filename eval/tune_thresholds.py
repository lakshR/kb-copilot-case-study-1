"""Tune abstain cutoffs on the DEV split only (brief Section 2: 'tune against evidence').
Updates configs/versions.json and writes eval/results/threshold_tuning.json.
Re-run after ANY architecture / chunking / model change."""
import json, sys
import numpy as np
sys.path.insert(0, "src")
from kbcopilot import registry
from kbcopilot.retrieval import Index
from kbcopilot.evaluation import load_golden, top_scores, tune_threshold

cfg = registry.load_versions()
ix = Index(cfg["common"])
dev = load_golden("dev")
report = {}
for name, mode in (("v1", "dense"), ("v2", "hybrid+rerank"), ("fallback_bm25", "bm25")):
    sc = top_scores(ix, mode, dev)
    t, stats = tune_threshold(sc)
    ans = [s for g, s in sc if g["answerable"]]
    q25 = float(np.percentile(ans, 25))
    report[name] = dict(mode=mode, threshold=round(t, 3), conf_high_q25=round(q25, 3), **stats,
                        unanswerable_scores=sorted(round(s, 2) for g, s in sc if not g["answerable"]),
                        answerable_min=round(min(ans), 2), answerable_median=round(float(np.median(ans)), 2))
    if name == "fallback_bm25":
        cfg["common"]["fallback_bm25_threshold"] = round(t, 3)
    else:
        cfg["versions"][name]["threshold"] = round(t, 3)
        cfg["versions"][name]["router"]["conf_high"] = round(q25, 3)
json.dump(cfg, open("configs/versions.json", "w"), indent=2)
json.dump(report, open("eval/results/threshold_tuning.json", "w"), indent=2)
print(json.dumps(report, indent=2))
