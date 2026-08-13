"""Orchestrate cached hybrid retrieval without owning candidate or payload I/O.

The MCP server composes :class:`HybridSearch` with the direct parent-aware fetch function in
:mod:`ihv.retrieval_fetch`. This module owns BM25 cache lifecycle and the fusion,
deduplication, reranking, and formatting pipeline over candidates collected by
:mod:`ihv.retrieval_candidates`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ihv.bm25 import BM25Index
from ihv.retrieval_bm25 import refresh_bm25_index
from ihv.retrieval_candidates import (
    merge_keyword_candidates as _merge_keyword_candidates,
    query_dense_candidates as _query_dense_candidates,
)
from ihv.retrieval_config import RetrievalConfig
from ihv.retrieval_ranking import (
    RetrievalRerankRequest,
    combine_candidate_scores,
    dedupe_ranked_candidates_by_parent,
    rerank_candidates,
)
from ihv.result_formatting import format_search_result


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
        combined = combine_candidate_scores(
            dense.candidates,
            vec_ids=dense.candidate_ids,
            vec_scores=dense.candidate_scores,
            kw_ids=keyword_ids,
            kw_scores=keyword_scores,
            keyword_weight=self.config.keyword_weight,
        )

        if self.config.hierarchical_enabled and combined:
            combined = dedupe_ranked_candidates_by_parent(combined)
        if self.config.rerank_enabled and combined:
            combined = rerank_candidates(
                RetrievalRerankRequest(
                    combined=combined,
                    query_vector=dense.query_vector,
                    embedder=self.embedder,
                    limit=limit,
                    rerank_top_n_default=self.config.rerank_top_n_default,
                    rerank_text_chars=self.config.rerank_text_chars,
                )
            )

        return [
            format_search_result(
                chunk_id=item["id"],
                title=item["title"],
                url=item["url"],
            )
            for _, item in combined[:limit]
        ]


__all__ = ["HybridSearch"]
