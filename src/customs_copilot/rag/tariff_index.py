from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import unicodedata
from pathlib import Path

from rank_bm25 import BM25Okapi

from customs_copilot.providers.base import ModelProvider
from customs_copilot.schemas.tariff import TariffCandidate, TariffEntry

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_tariff_text(text: str) -> list[str]:
    """Normalize French/English accents and extract alphanumeric tokens + HS prefixes."""
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    tokens = _TOKEN_RE.findall(normalized.lower())
    expanded: list[str] = list(tokens)
    for tok in tokens:
        if tok.isdigit() and len(tok) >= 6:
            expanded.append(tok[:4])
            expanded.append(tok[:6])
    return expanded


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class TariffHybridIndex:
    """Hybrid BM25 + Dense Embedding + RRF + Neural Reranking index over Tunisian NGP tariffs."""

    def __init__(
        self,
        entries: list[TariffEntry],
        cache_dir: Path | None = None,
        cache_namespace: str = "default",
    ) -> None:
        if not entries:
            raise ValueError("TariffHybridIndex requires at least one TariffEntry.")
        self._entries = entries
        self._corpus_texts = [e.to_search_text() for e in entries]
        self._tokenized_corpus = [tokenize_tariff_text(t) for t in self._corpus_texts]
        self._bm25 = BM25Okapi(self._tokenized_corpus)
        self._embeddings: list[list[float]] | None = None
        self._cache_dir = cache_dir
        self._cache_namespace = cache_namespace

    @classmethod
    def from_json_file(
        cls,
        json_path: Path,
        cache_dir: Path | None = None,
        cache_namespace: str = "default",
    ) -> TariffHybridIndex:
        raw_items = json.loads(json_path.read_text(encoding="utf-8"))
        entries = [TariffEntry.model_validate(item) for item in raw_items]
        return cls(entries=entries, cache_dir=cache_dir, cache_namespace=cache_namespace)

    @property
    def entries(self) -> list[TariffEntry]:
        return self._entries

    def get_by_ngp(self, ngp_code: str) -> TariffEntry | None:
        digits = re.sub(r"\D", "", ngp_code)
        for entry in self._entries:
            if entry.ngp_code == digits:
                return entry
        return None

    def _cache_file_path(self) -> Path | None:
        if self._cache_dir is None:
            return None
        payload = json.dumps(self._corpus_texts, ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()[:16]
        safe_ns = re.sub(r"[^a-zA-Z0-9._-]+", "_", self._cache_namespace)
        return self._cache_dir / f"embeddings_{safe_ns}_{digest}.json"

    async def ensure_embeddings(self, provider: ModelProvider, batch_size: int = 32) -> None:
        """Compute or load cached passage embeddings for all tariff entries."""
        if self._embeddings is not None:
            return

        cache_path = self._cache_file_path()
        if cache_path is not None and cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, list) and len(cached) == len(self._entries):
                self._embeddings = [[float(v) for v in row] for row in cached]
                logger.info(
                    "Loaded %d cached tariff embeddings from %s",
                    len(cached),
                    cache_path,
                )
                return

        vectors: list[list[float]] = []
        for start in range(0, len(self._corpus_texts), batch_size):
            batch = self._corpus_texts[start : start + batch_size]
            batch_vecs = await provider.embed_texts(batch, input_type="passage")
            vectors.extend(batch_vecs)

        self._embeddings = vectors
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(vectors), encoding="utf-8")
            logger.info("Cached %d tariff embeddings to %s", len(vectors), cache_path)

    async def search(
        self,
        query: str,
        provider: ModelProvider,
        top_k: int = 5,
        rrf_pool_size: int = 10,
        rrf_k: int = 60,
        use_reranker: bool = True,
    ) -> list[TariffCandidate]:
        """Run BM25 + Dense Vector + RRF fusion, then optionally rerank with NIM Reranker."""
        await self.ensure_embeddings(provider)
        assert self._embeddings is not None

        # 1. Sparse BM25 scores
        q_tokens = tokenize_tariff_text(query)
        raw_bm25 = self._bm25.get_scores(q_tokens)
        bm25_scores: list[float] = [float(s) for s in raw_bm25]

        # 2. Dense vector scores
        query_vec = (await provider.embed_texts([query], input_type="query"))[0]
        vector_scores: list[float] = [
            _cosine_similarity(query_vec, doc_vec) for doc_vec in self._embeddings
        ]

        # 3. Reciprocal Rank Fusion (RRF)
        bm25_order = sorted(range(len(self._entries)), key=lambda i: bm25_scores[i], reverse=True)
        vec_order = sorted(range(len(self._entries)), key=lambda i: vector_scores[i], reverse=True)
        bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}
        vec_rank = {idx: rank for rank, idx in enumerate(vec_order, start=1)}

        candidates: list[TariffCandidate] = []
        for idx, entry in enumerate(self._entries):
            rrf = (1.0 / (rrf_k + bm25_rank[idx])) + (1.0 / (rrf_k + vec_rank[idx]))
            candidates.append(
                TariffCandidate(
                    entry=entry,
                    bm25_score=bm25_scores[idx],
                    vector_score=vector_scores[idx],
                    rrf_score=rrf,
                )
            )

        candidates.sort(key=lambda c: c.rrf_score, reverse=True)
        pool = candidates[: min(rrf_pool_size, len(candidates))]

        # 4. Neural reranking on top RRF pool
        if use_reranker and len(pool) > 1:
            try:
                passages = [c.entry.to_search_text() for c in pool]
                ranked_pairs = await provider.rerank(
                    query=query, passages=passages, top_k=min(top_k, len(pool))
                )
                reranked: list[TariffCandidate] = []
                for pool_idx, score in ranked_pairs:
                    if 0 <= pool_idx < len(pool):
                        item = pool[pool_idx]
                        reranked.append(item.model_copy(update={"rerank_score": score}))
                if reranked:
                    return reranked
            except Exception as exc:
                logger.warning("Reranker failed (%s); returning RRF-ordered candidates.", exc)

        return pool[:top_k]
