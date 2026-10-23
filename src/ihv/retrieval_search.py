"""Orchestrate cached hybrid retrieval without owning candidate or payload I/O.

The MCP server composes :class:`HybridSearch` with the direct parent-aware fetch function in
:mod:`ihv.retrieval_fetch`. This module owns BM25 cache lifecycle and the fusion,
deduplication, reranking, and formatting pipeline over candidates collected by
:mod:`ihv.retrieval_candidates`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ihv.bm25 import BM25Index
from ihv.retrieval_bm25 import refresh_bm25_index
from ihv.retrieval_candidates import (
    RetrievalSearchCandidate,
    merge_keyword_candidates as _merge_keyword_candidates,
    query_dense_candidates as _query_dense_candidates,
)
from ihv.retrieval_config import RetrievalConfig
from ihv.result_formatting import format_search_result


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Return cosine similarity, or zero when either vector has zero magnitude."""
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=False):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 0.0:
        return 0.0
    return dot / denom


def _minmax_normalize(values: Sequence[float]) -> list[float]:
    """Normalize scores to zero through one, keeping equal scores at zero."""
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high <= low:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


@dataclass
class HybridSearch:
    """Run hybrid Qdrant search while retaining only the optional BM25 cache.

    Attributes:
        qdrant: Qdrant client used for dense search and BM25 refresh reads.
        embedder: Embedding runtime used for queries and optional reranking.
        config: Shared retrieval settings.
        bm25_index: Cached BM25 index built from stored chunk payload text.
        bm25_built_at: Unix timestamp of the last successful BM25 index rebuild.
    """

    qdrant: Any
    embedder: Any
    config: RetrievalConfig
    bm25_index: BM25Index | None = None
    bm25_built_at: float = 0.0

    def _maybe_build_bm25_index(self) -> BM25Index | None:
        """Build or reuse a BM25 index over stored payload text.

        Returns:
            The cached or newly rebuilt BM25 index, or ``None`` when hybrid search is disabled.
            If scrolling Qdrant fails, the previous cached index is reused.
        """
        if not self.config.hybrid_enabled:
            return None

        now = time.time()
        if self.bm25_index is not None and (now - self.bm25_built_at) < max(
            5, self.config.bm25_refresh_seconds
        ):
            return self.bm25_index

        refresh = refresh_bm25_index(
            self.qdrant,
            collection=self.config.collection,
            hierarchical_enabled=self.config.hierarchical_enabled,
            hierarchical_use_child_filter=self.config.hierarchical_use_child_filter,
            fallback=self.bm25_index,
        )
        self.bm25_index = refresh.index
        if refresh.refreshed:
            self.bm25_built_at = now
        return self.bm25_index

    def search_results(self, query: str, top_k: int) -> list[dict[str, str]]:
        """Run the configured retrieval pipeline and return lightweight results.

        Args:
            query: Raw search query text.
            top_k: Requested number of results before internal clamping.

        Returns:
            Formatted search results after vector search, optional BM25 fusion, parent
            deduplication, and optional reranking.
        """
        query_text = (query or "").strip()
        if not query_text:
            return []

        limit = max(1, min(int(top_k), 50))
        dense = _query_dense_candidates(
            self.qdrant,
            self.embedder,
            self.config,
            query_text=query_text,
            limit=limit,
        )
        if dense is None:
            return []

        keyword_ids, keyword_scores = _merge_keyword_candidates(
            self._maybe_build_bm25_index(),
            dense.candidates,
            query_text=query_text,
            limit=limit,
            allowed_path_prefixes=self.config.allowed_path_prefixes,
        )
        vec_norm_by_id = dict(
            zip(dense.candidate_ids, _minmax_normalize(dense.candidate_scores), strict=False)
        )
        kw_norm_by_id = dict(zip(keyword_ids, _minmax_normalize(keyword_scores), strict=False))
        combined: list[tuple[float, RetrievalSearchCandidate]] = []
        for chunk_id, item in dense.candidates.items():
            vec_n = float(vec_norm_by_id.get(chunk_id, 0.0))
            kw_n = float(kw_norm_by_id.get(chunk_id, 0.0))
            combined_score = (1.0 - self.config.keyword_weight) * vec_n + (
                self.config.keyword_weight * kw_n
            )
            combined.append((combined_score, item))
        combined.sort(key=lambda item: item[0], reverse=True)

        if self.config.hierarchical_enabled and combined:
            deduped: list[tuple[float, RetrievalSearchCandidate]] = []
            seen_parent_keys: set[str] = set()
            for combined_score, item in combined:
                parent_key = str(item.get("parent_id") or item.get("id"))
                if parent_key in seen_parent_keys:
                    continue
                seen_parent_keys.add(parent_key)
                deduped.append((combined_score, item))
            combined = deduped
        if self.config.rerank_enabled and combined:
            combined = self._rerank(combined, dense.query_vector, limit)

        return [
            format_search_result(
                chunk_id=item["id"],
                title=item["title"],
                url=item["url"],
            )
            for _, item in combined[:limit]
        ]

    def _rerank(
        self,
        combined: list[tuple[float, RetrievalSearchCandidate]],
        query_vector: Sequence[float],
        limit: int,
    ) -> list[tuple[float, RetrievalSearchCandidate]]:
        """Rerank the configured window, retaining fused order if embedding fails.

        Args:
            combined: Candidates after fusion and optional parent deduplication.
            query_vector: Dense query vector used to score document vectors.
            limit: Clamped search result count used to size the rerank window.

        Returns:
            Reordered window followed by untouched candidates, or the fused order on failure.
        """
        combined = list(combined)
        rerank_n = max(limit, limit * 3, self.config.rerank_top_n_default)
        top = combined[:rerank_n]
        texts = [
            str(item.get("text") or "")[: max(0, self.config.rerank_text_chars)]
            for _, item in top
        ]
        try:
            doc_vectors = [vector.tolist() for vector in self.embedder.embed(texts)]
            similarities = [
                _cosine_similarity(query_vector, document_vector)
                for document_vector in doc_vectors
            ]
            similarity_scores = _minmax_normalize(similarities)
            reranked = list(zip(similarity_scores, top, strict=True))
            reranked.sort(key=lambda item: item[0], reverse=True)
            return [item[1] for item in reranked] + combined[rerank_n:]
        except Exception:
            return combined


__all__ = ["HybridSearch"]
