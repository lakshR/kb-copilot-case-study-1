"""Index + retrievers: dense (sentence-transformers), sparse (BM25), hybrid (RRF),
and a cross-encoder re-ranker. ACL filtering happens BEFORE ranking, so
documents above the caller's tier can never reach the context window."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import chunk_corpus
from .guard import allowed_tiers

ROOT = Path(__file__).resolve().parents[2]


def load_corpus(path=None):
    path = path or ROOT / "data/corpus.jsonl"
    return [json.loads(l) for l in open(path)]


def tokenize(s):
    s = s.lower()
    toks = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", s)
    out = []
    for t in toks:  # keep 'e-4102' whole AND its parts
        out.append(t)
        if "-" in t:
            out.extend(t.split("-"))
    return out


class Index:
    def __init__(self, common, docs=None, embedding_model=None):
        self.common = common
        self.docs = docs or load_corpus()
        self.chunks = chunk_corpus(self.docs, common["chunking"])
        self.model_name = embedding_model or common["embedding_model"]
        self._model = None
        self._ce = None
        self.emb = self._embed_chunks()
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.tier = np.array([c["tier"] for c in self.chunks])

    # -- models (lazy) -----------------------------------------------------
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def cross_encoder(self):
        if self._ce is None:
            from sentence_transformers import CrossEncoder
            self._ce = CrossEncoder(self.common["reranker_model"])
        return self._ce

    def _embed_chunks(self):
        key = hashlib.sha1((self.model_name + "".join(c["text"] for c in self.chunks)).encode()).hexdigest()[:12]
        cache = ROOT / "data" / f"emb_{key}.npy"
        if cache.exists():
            return np.load(cache)
        e = self.model.encode([c["text"] for c in self.chunks], normalize_embeddings=True,
                              show_progress_bar=False)
        np.save(cache, e)
        return e

    def _mask(self, role):
        return np.isin(self.tier, list(allowed_tiers(role)))

    # -- retrievers: return list[(chunk_idx, score)] sorted desc -----------------
    def dense(self, query, role, k):
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        s = self.emb @ q
        s = np.where(self._mask(role), s, -9)
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx if s[i] > -9]

    def sparse(self, query, role, k):
        s = np.array(self.bm25.get_scores(tokenize(query)))
        s = np.where(self._mask(role), s, -9)
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx if s[i] > 0]

    def hybrid(self, query, role, k, rrf_k=60, w_dense=1.0, w_sparse=1.0, pool=30):
        fused = {}
        for w, lst in ((w_dense, self.dense(query, role, pool)), (w_sparse, self.sparse(query, role, pool))):
            for rank, (i, _) in enumerate(lst):
                fused[i] = fused.get(i, 0.0) + w / (rrf_k + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]

    def rerank(self, query, candidates, k):
        if not candidates:
            return []
        pairs = [(query, self.chunks[i]["text"]) for i, _ in candidates]
        sc = self.cross_encoder.predict(pairs, show_progress_bar=False)
        order = np.argsort(-sc)[:k]
        return [(candidates[int(o)][0], float(sc[int(o)])) for o in order]
