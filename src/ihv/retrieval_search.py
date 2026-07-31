"""Run cached hybrid retrieval without owning payload fetch behavior.

The MCP server composes :class:`HybridSearch` with the direct parent-aware fetch function in
:mod:`ihv.retrieval_fetch`. This module owns only query embedding, dense candidate collection,
BM25 cache lifecycle, score fusion, hierarchy-aware deduplication, and optional reranking.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ihv.bm25 import BM25Index
from ihv.retrieval_bm25 import refresh_bm25_index
from ihv.retrieval_config import RetrievalConfig
from ihv.retrieval_filters import build_child_chunk_filter
from ihv.retrieval_ranking import (
    RetrievalRerankRequest,
    combine_candidate_scores,
    dedupe_ranked_candidates_by_parent,
    rerank_candidates,
)
from ihv.retrieval_support import (
    RetrievalSearchCandidate,
    build_search_candidate,
    normalize_payload_fields,
    path_allowed,
)
from ihv.result_formatting import format_search_result


@dataclass(frozen=True)
class _DenseSearchResult:
    """Keep one dense query vector aligned with its accepted candidate scores.

    Attributes:
        query_vector: Embedded query used for dense search and optional reranking.
        candidates: Accepted candidates keyed by their Qdrant identifiers.
        candidate_ids: Accepted identifiers in dense-result order.
        candidate_scores: Raw Qdrant scores aligned with ``candidate_ids``.
    """

    query_vector: list[float]
    candidates: dict[str, RetrievalSearchCandidate]
    candidate_ids: list[str]
    candidate_scores: list[float]


def _query_dense_candidates(
    qdrant: Any,
    embedder: Any,
    config: RetrievalConfig,
    *,
    query_text: str,
    limit: int,
) -> _DenseSearchResult | None:
    """Query Qdrant and normalize the in-scope dense candidates.

    Args:
        qdrant: Qdrant client used for the vector query.
        embedder: Embedding runtime that produces the query vector.
        config: Shared retrieval settings for collection, hierarchy, and path scope.
        query_text: Non-empty normalized query text.
        limit: Clamped maximum number of dense results.

    Returns:
        The query vector and accepted candidate scores, or ``None`` when Qdrant rejects the
        query. Embedding failures intentionally propagate to preserve the server contract.
    """
    query_vector = next(iter(embedder.embed([query_text]))).tolist()
    query_filter = build_child_chunk_filter(
        hierarchical_enabled=config.hierarchical_enabled,
        hierarchical_use_child_filter=config.hierarchical_use_child_filter,
    )
    query_kwargs: dict[str, Any] = {
        "collection_name": config.collection,
        "query": query_vector,
        "limit": limit,
        "with_payload": True,
    }
    if query_filter is not None:
        query_kwargs["query_filter"] = query_filter

    try:
        response = qdrant.query_points(**query_kwargs)
    except Exception:
        return None

    candidates: dict[str, RetrievalSearchCandidate] = {}
    candidate_ids: list[str] = []
    candidate_scores: list[float] = []
    for hit in response.points if response else []:
        fields = normalize_payload_fields(hit.payload or {})
        if not path_allowed(fields.source_path, config.allowed_path_prefixes):
            continue
        chunk_id = str(hit.id)
        score = float(getattr(hit, "score", 0.0) or 0.0)
        candidates[chunk_id] = build_search_candidate(
            chunk_id=chunk_id,
            title=fields.title,
            source_path=fields.source_path,
            text=fields.text,
            vec_score=score,
            parent_id=fields.parent_id,
        )
        candidate_ids.append(chunk_id)
        candidate_scores.append(score)
    return _DenseSearchResult(
        query_vector=query_vector,
        candidates=candidates,
        candidate_ids=candidate_ids,
        candidate_scores=candidate_scores,
    )


def _merge_keyword_candidates(
    index: BM25Index | None,
    candidates: dict[str, RetrievalSearchCandidate],
    *,
    query_text: str,
    limit: int,
    allowed_path_prefixes: tuple[str, ...],
) -> tuple[list[str], list[float]]:
    """Merge in-scope BM25 matches into the dense candidate inventory.

    Args:
        index: Cached BM25 index, or ``None`` when hybrid search is disabled or unavailable.
        candidates: Mutable dense candidate inventory updated with keyword scores and matches.
        query_text: Non-empty normalized query text.
        limit: Clamped result limit used to size the wider keyword candidate window.
        allowed_path_prefixes: Optional source-path prefixes allowed in returned results.

    Returns:
        Keyword candidate identifiers and raw scores in matching order.
    """
    if index is None:
        return [], []

    keyword_ids: list[str] = []
    keyword_scores: list[float] = []
    for document, score in index.search(query_text, limit=limit * 3):
        source_path = str(document.url or "")
        if not path_allowed(source_path, allowed_path_prefixes):
            continue
        chunk_id = document.id
        existing = candidates.get(chunk_id)
        if existing is None:
            candidates[chunk_id] = build_search_candidate(
                chunk_id=chunk_id,
                title=document.title,
                source_path=source_path,
                text=document.text,
                kw_score=score,
            )
        else:
            existing["kw_score"] = float(score)
        keyword_ids.append(chunk_id)
        keyword_scores.append(float(score))
    return keyword_ids, keyword_scores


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
