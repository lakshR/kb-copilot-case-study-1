"""The versioned RAG pipeline + the Copilot facade that reads the ACTIVE version
from the registry on every request (so a rollback takes effect immediately)."""
import json
import re
import time
from pathlib import Path

from . import faults, registry
from .guard import find_conflicts, scan_injection, validate
from .llm import (AnthropicProvider, ExtractiveProvider, Router, SYSTEM_PROMPT,
                  call_with_deadline)
from .retrieval import Index

ROOT = Path(__file__).resolve().parents[2]
REQ_LOG = ROOT / "logs/requests.jsonl"
ABSTAIN_MSG = ("INSUFFICIENT SOURCES - the knowledge base does not contain a grounded answer. "
               "Recommend escalating to a senior (L2) agent rather than sending a guess.")


def fmt_source(c, with_meta):
    meta = f" status={c['status'].upper()} version={c['version']}" if with_meta else ""
    return f"<source id=\"{c['chunk_id']}\" title=\"{c['title']}\"{meta}>\n{c['text']}\n</source>"


def assemble(chunks, budget, top_share, with_meta):
    """Context assembly: the single highest-scoring source gets a guaranteed,
    never-truncated share (`top_share` of the budget); the rest share the remainder."""
    if not chunks:
        return "", []
    used = []
    top = chunks[0]
    parts = [fmt_source(top, with_meta)]
    used.append(top)
    rest = chunks[1:]
    remaining = max(0, budget - max(len(parts[0]), int(budget * top_share)))
    each = remaining // max(1, len(rest)) if rest else 0
    for c in rest:
        txt = c["text"][:each]
        if len(txt) < 80:
            continue
        cc = dict(c, text=txt)
        parts.append(fmt_source(cc, with_meta))
        used.append(c)
    return "\n".join(parts), used


class Pipeline:
    def __init__(self, name, vcfg, common, index, providers, router, log=True):
        self.name, self.v, self.common, self.index = name, vcfg, common, index
        self.providers, self.router, self.log = providers, router, log

    # ---- retrieval ----------------------------------------------------------
    def _retrieve_primary(self, query, role):
        faults.maybe_fail("retriever", self.common["timeouts"]["retriever_s"])
        v, ix = self.v, self.index
        if v["retriever"] == "dense":
            return ix.dense(query, role, v["top_k"] + 2)
        cand = ix.hybrid(query, role, v["candidate_n"], rrf_k=v.get("rrf_k", 60))
        return ix.rerank(query, cand, v["top_k"] + 2) if v.get("rerank") else cand[: v["top_k"] + 2]

    def _retrieve_fallback(self, query, role):
        return self.index.sparse(query, role, self.v["top_k"] + 2)

    def _resolve_superseded(self, chunks):
        """Replace each superseded chunk with its CURRENT counterpart (same family + section).
        Report a conflict only when the underlying text actually differs."""
        body = lambda c: c["text"].split("\n", 1)[-1]
        out, conflicts, seen = [], [], set()
        for c in chunks:
            if c["status"] == "current":
                if c["chunk_id"] not in seen:
                    out.append(c); seen.add(c["chunk_id"])
                continue
            cur = next((x for x in self.index.chunks if x["family"] == c["family"] and x["status"] == "current"
                        and x["section"] == c["section"]), None)
            if cur is None:
                out.append(c)  # nothing newer to use: keep, but flag as stale
                conflicts.append(dict(family=c["family"], stale=c["chunk_id"], current=None,
                                      stale_version=c["version"], current_version="(none found)"))
                continue
            if body(cur) != body(c):
                conflicts.append(dict(family=c["family"], stale=c["chunk_id"], current=cur["chunk_id"],
                                      stale_version=c["version"], current_version=cur["version"]))
            if cur["chunk_id"] not in seen:
                out.append(dict(cur, score=c["score"])); seen.add(cur["chunk_id"])
        return out, conflicts

    # ---- main ----------------------------------------------------------------
    def answer(self, query, role="agent_l1"):
        T, ev, warn = {}, [], []
        t_all = time.perf_counter()
        com = self.common

        t = time.perf_counter()
        mode = "primary"
        try:
            hits = call_with_deadline(self._retrieve_primary, com["timeouts"]["retriever_s"], query, role)
            thr = self.v["threshold"]
        except Exception as e:  # error OR timeout -> degrade to BM25-only retrieval
            ev.append(dict(type="retriever_fallback", reason=type(e).__name__ + ": " + str(e)[:80]))
            hits = self._retrieve_fallback(query, role)
            mode, thr = "bm25_fallback", com["fallback_bm25_threshold"]
            warn.append("Primary retriever failed - using keyword-only fallback retrieval (lower recall).")
        T["retrieve_ms"] = (time.perf_counter() - t) * 1000

        chunks = [dict(self.index.chunks[i], score=s) for i, s in hits]
        # prompt-injection quarantine: never let flagged chunks reach the model
        quarantined = []
        clean = []
        for c in chunks:
            m = scan_injection(c["text"])
            if m and self.v.get("quarantine", True):
                quarantined.append(dict(chunk_id=c["chunk_id"], matched=m[:3]))
            else:
                clean.append(c)
        if quarantined:
            warn.append(f"Quarantined {len(quarantined)} chunk(s) containing instruction-like text: "
                        + ", ".join(q["chunk_id"] for q in quarantined))
        chunks = clean[: self.v["top_k"]]
        conf = chunks[0]["score"] if chunks else float("-inf")

        res = dict(version=self.name, query=query, role=role, retrieval_mode=mode, confidence=conf,
                   threshold=thr, abstained=False, answer="", citations=[], warnings=warn, events=ev,
                   quarantined=quarantined, model=None, route=None, conflicts=[],
                   sources=[dict(chunk_id=c["chunk_id"], doc_id=c["doc_id"], score=round(c["score"], 3))
                            for c in chunks], validation={})

        if not chunks or conf < thr:
            res.update(abstained=True, answer=ABSTAIN_MSG, abstain_reason="low_confidence")
            return self._finish(res, T, t_all)

        conflicts = []
        if self.v.get("conflict_detection"):
            chunks, conflicts = self._resolve_superseded(chunks)
            for cf_ in conflicts:
                warn.append(f"CONFLICT: {cf_['family']} v{cf_['stale_version']} (superseded) says something different from "
                            f"v{cf_['current_version']} (current). Draft uses the CURRENT version only; verify before sending.")
        res["conflicts"] = conflicts

        ctx_text, ctx_chunks = assemble(chunks, com["context_chars"], com["top_source_share"],
                                        with_meta=bool(self.v.get("conflict_detection")))
        n_docs = len({c["doc_id"] for c in ctx_chunks})
        target, why = self.router.decide(query, conf, n_docs, bool(conflicts))
        res["route"] = dict(target=target, reasons=why)

        user = f"{ctx_text}\n\nQUESTION: {query}"
        order = [target, "large" if target == "small" else "small", "offline"]
        t = time.perf_counter()
        raw = None
        for tgt in order:
            prov = self.providers[tgt]
            try:
                raw = call_with_deadline(prov.generate, com["timeouts"]["llm_s"], SYSTEM_PROMPT, user,
                                         ctx_chunks, com["max_tokens"], com["temperature"],
                                         com["timeouts"]["llm_s"])
                res["model"] = prov.name
                self.router.spent += getattr(prov, "cost", lambda: 0.0)()
                break
            except Exception as e:
                ev.append(dict(type="llm_fallback", failed=prov.name, reason=type(e).__name__ + ": " + str(e)[:80]))
        T["generate_ms"] = (time.perf_counter() - t) * 1000
        if len([e for e in ev if e["type"] == "llm_fallback"]):
            warn.append("Generation fallback used: " + " -> ".join(
                [e["failed"] for e in ev if e["type"] == "llm_fallback"] + [res["model"] or "none"]))

        if res["model"] == "extractive-offline":
            warn.append("Offline extractive draft (no generation model available): verbatim KB sentences only - verify before sending.")
        if raw is None or raw.strip().startswith("INSUFFICIENT_SOURCES"):
            res.update(abstained=True, answer=ABSTAIN_MSG, abstain_reason="model_declined")
            return self._finish(res, T, t_all)

        text, info = validate(raw, ctx_chunks)
        res["validation"] = info
        if info["dropped_uncited"]:
            warn.append(f"Dropped {len(info['dropped_uncited'])} uncited line(s) from the draft.")
        if not info["citations"]:
            res.update(abstained=True, answer=ABSTAIN_MSG, abstain_reason="no_valid_citations")
            return self._finish(res, T, t_all)
        res.update(answer=text, citations=info["citations"])
        return self._finish(res, T, t_all)

    def _finish(self, res, T, t_all):
        T["total_ms"] = (time.perf_counter() - t_all) * 1000
        res["timings"] = {k: round(v, 1) for k, v in T.items()}
        if self.log:
            REQ_LOG.parent.mkdir(exist_ok=True)
            with open(REQ_LOG, "a") as fh:
                fh.write(json.dumps(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), **res), default=str) + "\n")
        return res


class Copilot:
    """Facade. `answer()` resolves the active version from the registry per call."""

    def __init__(self, gen="llm", log=True, index=None):
        self.cfg = registry.load_versions()
        self.common = self.cfg["common"]
        self.index = index or Index(self.common)
        self.log = log
        if gen == "llm":
            p = self.common["providers"]
            self.providers = {
                "small": AnthropicProvider("claude-haiku-5-5", p["small"]["model"], "llm_small",
                                           p["small"]["price_in"], p["small"]["price_out"],
                                           p["small"].get("max_tokens"), p["small"].get("thinking_disabled", False)),
                "large": AnthropicProvider("claude-sonnet-5-5", p["large"]["model"], "llm_large",
                                           p["large"]["price_in"], p["large"]["price_out"],
                                           p["large"].get("max_tokens"), p["large"].get("thinking_disabled", False)),
                "offline": ExtractiveProvider()}
        else:  # offline stubs: same routing decisions, extractive drafting
            s, l = ExtractiveProvider(), ExtractiveProvider()
            s.name, l.name = "extractive(small-stub)", "extractive(large-stub)"
            s.target, l.target = "llm_small", "llm_large"
            self.providers = {"small": s, "large": l, "offline": ExtractiveProvider()}
        self._routers = {}
        self.warmup()

    def warmup(self):
        """Load embedding + reranker weights up front so the first request does not
        blow the retriever deadline (cold start)."""
        self.index.rerank("warm up", self.index.hybrid("warm up E-0000", "agent_l1", 4), 1)

    def pipeline(self, version=None):
        version = version or registry.active()
        vcfg = self.cfg["versions"][version]
        rcfg = {**self.common["router"], **vcfg.get("router", {})}
        router = self._routers.setdefault(version, Router(rcfg))
        return Pipeline(version, vcfg, self.common, self.index, self.providers, router, self.log)

    def answer(self, query, role="agent_l1", version=None):
        return self.pipeline(version).answer(query, role)

    def pipeline_with(self, version, **overrides):
        """Variant of a version with config overrides (used for red-team ablations)."""
        p = self.pipeline(version)
        p.v = {**p.v, **overrides}
        return p
