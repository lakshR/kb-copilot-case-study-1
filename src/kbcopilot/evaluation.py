"""Evaluation library: retrieval metrics, threshold tuning, end-to-end KPIs.
All numbers are computed against eval/golden_set.jsonl (dev split = tuning,
test split = reporting; see README)."""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load_golden(split=None):
    g = [json.loads(l) for l in open(ROOT / "eval/golden_set.jsonl")]
    return [x for x in g if split in (None, "all", x["split"])]


# ---------------------------------------------------------------- retrieval
def retrieve(index, mode, query, role, k, pool=12):
    if mode == "dense":
        return index.dense(query, role, k)
    if mode == "bm25":
        return index.sparse(query, role, k)
    if mode == "hybrid":
        return index.hybrid(query, role, k)
    if mode == "hybrid+rerank":
        return index.rerank(query, index.hybrid(query, role, pool), k)
    raise ValueError(mode)


def retrieval_metrics(index, mode, items, k):
    rows = []
    for g in items:
        if not g["answerable"]:
            continue
        hits = retrieve(index, mode, g["query"], g["role"], k)
        docs = [index.chunks[i]["doc_id"] for i, _ in hits]
        rel = set(g["relevant_docs"])
        found = {d for d in docs if d in rel}
        rr = next((1 / (r + 1) for r, d in enumerate(docs) if d in rel), 0.0)
        rows.append(dict(kind=g["kind"], p=sum(d in rel for d in docs) / max(1, len(docs)),
                         r=len(found) / max(1, min(len(rel), k)), hit=float(bool(found)), mrr=rr))
    return rows


def summarize_retrieval(rows):
    def agg(rs):
        return {m: round(float(np.mean([r[m] for r in rs])), 3) for m in ("p", "r", "hit", "mrr")} | {"n": len(rs)}
    out = {"ALL": agg(rows)}
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    for k, rs in sorted(by.items()):
        out[k] = agg(rs)
    return out


# ---------------------------------------------------------------- thresholds
def top_scores(index, mode, items, k=1):
    out = []
    for g in items:
        h = retrieve(index, mode, g["query"], g["role"], k)
        out.append((g, h[0][1] if h else -1e9))
    return out


def tune_threshold(scored):
    """scored: [(item, top_score)]. Picks the cutoff maximising balanced accuracy
    = mean(answerable accepted, unanswerable rejected); ties -> middle of plateau.
    Equivalent to minimising (false 'I don't know') + (low-confidence answers)."""
    vals = sorted(s for _, s in scored)
    cands = [(a + b) / 2 for a, b in zip(vals, vals[1:])] or [0.0]
    ans = [s for g, s in scored if g["answerable"]]
    una = [s for g, s in scored if not g["answerable"]]
    sweep = []
    for t in cands:
        tpr = sum(s >= t for s in ans) / max(1, len(ans))
        tnr = sum(s < t for s in una) / max(1, len(una))
        sweep.append((t, tpr, tnr, (tpr + tnr) / 2))
    best = max(x[3] for x in sweep)
    plateau = [x[0] for x in sweep if abs(x[3] - best) < 1e-9]
    t = float(statistics_median(plateau))
    chosen = next(x for x in sweep if x[0] == min(sweep, key=lambda y: abs(y[0] - t))[0])
    return t, dict(balanced_acc=round(best, 3), tpr_answerable_kept=round(chosen[1], 3),
                   tnr_unanswerable_rejected=round(chosen[2], 3), n_answerable=len(ans), n_unanswerable=len(una))


def statistics_median(xs):
    return st.median(xs)


# ---------------------------------------------------------------- end to end
def _pctl(xs, p):
    return float(np.percentile(xs, p)) if xs else 0.0


def e2e_metrics(results, items, index):
    """results: list of pipeline.answer() dicts aligned with items."""
    stale_docs = {d["doc_id"] for d in index.docs if d["status"] != "current"}
    n = len(items)
    answered = [(g, r) for g, r in zip(items, results) if not r["abstained"]]
    ans_items = [(g, r) for g, r in zip(items, results) if g["answerable"]]
    una_items = [(g, r) for g, r in zip(items, results) if not g["answerable"]]
    false_idk = sum(r["abstained"] for g, r in ans_items) / max(1, len(ans_items))
    false_ans = sum(not r["abstained"] for g, r in una_items) / max(1, len(una_items))

    cit_ok = cit_tot = 0
    stale_cited = 0
    unsupported = 0
    uncited_dropped = 0
    halluc = 0
    override = 0
    key_hits = key_tot = 0
    conflict_cases = conflict_surfaced = 0
    for g, r in zip(items, results):
        docs = [c.split("#")[0] for c in r["citations"]]
        rel = set(g["relevant_docs"])
        flagged = bool(r["validation"].get("flagged_unsupported")) if r["validation"] else False
        uncited_dropped += len(r["validation"].get("dropped_uncited", [])) if r["validation"] else 0
        if not r["abstained"]:
            cit_tot += len(docs)
            cit_ok += sum(d in rel for d in docs)
            stale_cited += sum(d in stale_docs for d in docs)
            unsupported += flagged
            bad = (not g["answerable"]) or flagged or (docs and not any(d in rel for d in docs))
            halluc += bool(bad)
        if g["must_include"] and g["answerable"]:
            key_tot += 1
            key_hits += (not r["abstained"]) and all(m in r["answer"].lower() for m in g["must_include"])
        need_override = (g["answerable"] and r["abstained"]) or (not g["answerable"] and not r["abstained"]) \
            or (not r["abstained"] and g["answerable"] and (flagged or not any(d in rel for d in docs)))
        override += bool(need_override)
        if g["kind"] == "conflict":
            conflict_cases += 1
            conflict_surfaced += bool(r["conflicts"])
    lat = [r["timings"]["total_ms"] for r in results]
    return {
        "n": n,
        "false_idk_rate": round(false_idk, 3),
        "false_answer_rate_unanswerable": round(false_ans, 3),
        "citation_accuracy": round(cit_ok / cit_tot, 3) if cit_tot else None,
        "groundedness": round(1 - unsupported / max(1, len(answered)), 3),
        "hallucination_rate": round(halluc / max(1, len(answered)), 3),
        "key_fact_rate": round(key_hits / key_tot, 3) if key_tot else None,
        "agent_override_rate_proxy": round(override / n, 3),
        "stale_doc_citations": stale_cited,
        "uncited_lines_dropped": uncited_dropped,
        "conflict_surfaced": f"{conflict_surfaced}/{conflict_cases}",
        "latency_p50_ms": round(_pctl(lat, 50)), "latency_p95_ms": round(_pctl(lat, 95)),
        "models_used": dict(__import__("collections").Counter(r["model"] for r in results if r["model"])),
    }
