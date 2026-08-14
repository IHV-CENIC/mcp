"""Collect normalized dense and keyword candidates for hybrid retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

from ihv.bm25 import BM25Index
from ihv.retrieval_config import RetrievalConfig
from ihv.retrieval_filters import (
    build_child_chunk_filter,
    path_allowed,
)
from ihv.retrieval_payloads import normalize_payload_fields


class RetrievalSearchCandidate(TypedDict):
    """Normalized search candidate fields shared across vector and keyword branches.

    Attributes:
        id: Chunk identifier used for later fetch operations.
        title: Human-readable title shown in search results.
        url: Source path or canonical URL for the candidate.
        text: Candidate text retained for reranking or fallback formatting.
        vec_score: Raw vector-search score before normalization.
        kw_score: Raw keyword-search score before normalization.
        parent_id: Parent chunk identifier when hierarchical retrieval is active.
    """

    id: str
    title: str
    url: str
    text: str
    vec_score: float
    kw_score: float
    parent_id: str | None


def build_search_candidate(
    *,
    chunk_id: str,
    title: str,
    source_path: str,
    text: str,
    vec_score: float = 0.0,
    kw_score: float = 0.0,
    parent_id: str | None = None,
) -> RetrievalSearchCandidate:
    """Build the candidate shape shared by vector and keyword collection.

    Args:
        chunk_id: Candidate chunk identifier.
        title: Human-readable title for result formatting.
        source_path: Source path or URL associated with the chunk.
        text: Candidate text retained for reranking and fetch fallback.
        vec_score: Raw vector score before normalization.
        kw_score: Raw keyword score before normalization.
        parent_id: Parent chunk identifier when hierarchical retrieval is enabled.

    Returns:
        A normalized typed-dict candidate record.
    """
    return {
        "id": chunk_id,
        "title": title,
        "url": source_path,
        "text": text,
        "vec_score": float(vec_score),
        "kw_score": float(kw_score),
        "parent_id": parent_id,
    }


@dataclass(frozen=True)
class DenseSearchResult:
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


def query_dense_candidates(
    qdrant: Any,
    embedder: Any,
    config: RetrievalConfig,
    *,
    query_text: str,
    limit: int,
) -> DenseSearchResult | None:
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
    return DenseSearchResult(
        query_vector=query_vector,
        candidates=candidates,
        candidate_ids=candidate_ids,
        candidate_scores=candidate_scores,
    )


def merge_keyword_candidates(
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


__all__ = [
    "DenseSearchResult",
    "RetrievalSearchCandidate",
    "build_search_candidate",
    "merge_keyword_candidates",
    "query_dense_candidates",
]
