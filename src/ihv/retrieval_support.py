"""Pure payload, candidate, and score helpers for retrieval flows."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence, TypedDict

from ihv.bm25 import BM25Doc, minmax_normalize


@dataclass(frozen=True)
class RetrievalPayloadFields:
    """Normalized Qdrant payload fields shared across retrieval code paths.

    Attributes:
        source_path: Stable source path associated with the retrieved chunk.
        title: Human-readable title with source-path fallback applied.
        text: Chunk text used by search, reranking, and fetch formatting.
        parent_id: Parent chunk identifier when the payload belongs to a child chunk.
        page_start: Optional starting page metadata preserved from the payload.
        page_end: Optional ending page metadata preserved from the payload.
    """

    source_path: str
    title: str
    text: str
    parent_id: str | None
    page_start: Any
    page_end: Any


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


def normalize_payload_fields(
    payload: dict[str, Any],
    *,
    title_fallback: str = "",
) -> RetrievalPayloadFields:
    """Normalize the shared payload fields used by BM25, search, and fetch flows.

    Args:
        payload: Raw Qdrant payload dictionary.
        title_fallback: Fallback title used when the payload omits both title and source path.

    Returns:
        A normalized payload view with consistent string conversion and parent metadata.
    """
    source_path = str(payload.get("source_path") or "")
    parent_id = payload.get("parent_chunk_id") or None
    return RetrievalPayloadFields(
        source_path=source_path,
        title=str(payload.get("title") or source_path or title_fallback),
        text=str(payload.get("text") or ""),
        parent_id=str(parent_id) if parent_id else None,
        page_start=payload.get("page_start", ""),
        page_end=payload.get("page_end", ""),
    )


def payload_result_url(
    payload: dict[str, Any],
    *,
    source_path: str,
    fallback: str = "",
) -> str:
    """Return the fetch-result URL field while preserving existing fallback order.

    Args:
        payload: Raw Qdrant payload dictionary.
        source_path: Normalized source path derived from the payload.
        fallback: Final fallback used when neither payload URL nor source path exist.

    Returns:
        The URL-like value exposed by fetch results.
    """
    return str(payload.get("url") or source_path or fallback)


def build_bm25_doc_from_payload(
    *,
    point_id: Any,
    payload: dict[str, Any],
) -> BM25Doc | None:
    """Convert one Qdrant payload into a BM25 document when text is available.

    Args:
        point_id: Qdrant point identifier associated with the payload.
        payload: Raw payload retrieved from Qdrant.

    Returns:
        A BM25 document built from normalized payload fields, or `None` when the
        payload has no searchable text.
    """
    fields = normalize_payload_fields(payload)
    if not fields.text:
        return None
    return BM25Doc(
        id=str(point_id),
        title=fields.title,
        url=fields.source_path,
        text=fields.text,
    )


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
    """Build the normalized candidate shape shared by vector and keyword search flows.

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


def path_allowed(source_path: str, allowed_path_prefixes: Sequence[str]) -> bool:
    """Return whether a retrieval result is allowed by prefix scope.

    Args:
        source_path: Candidate source path to test.
        allowed_path_prefixes: Prefixes allowed for the current retrieval request.

    Returns:
        `True` when the result is in scope, or when no path restrictions are configured.
    """
    if not allowed_path_prefixes:
        return True
    return any(source_path.startswith(prefix) for prefix in allowed_path_prefixes)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        a: First dense vector.
        b: Second dense vector.

    Returns:
        The cosine similarity score, or `0.0` when either vector has zero magnitude.
    """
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


def normalized_score_map(ids: Sequence[str], scores: Sequence[float]) -> dict[str, float]:
    """Normalize a score list and map the results back to chunk IDs.

    Args:
        ids: Candidate identifiers aligned with the raw scores.
        scores: Raw scores to min-max normalize.

    Returns:
        A dictionary mapping each candidate ID to its normalized score.
    """
    return dict(zip(ids, minmax_normalize(list(scores)), strict=False))


__all__ = [
    "RetrievalPayloadFields",
    "RetrievalSearchCandidate",
    "build_bm25_doc_from_payload",
    "build_search_candidate",
    "cosine_similarity",
    "normalize_payload_fields",
    "normalized_score_map",
    "path_allowed",
    "payload_result_url",
]
