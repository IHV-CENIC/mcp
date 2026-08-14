"""Fuse, deduplicate, and rerank normalized retrieval candidates."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ihv.retrieval_candidates import RetrievalSearchCandidate


@dataclass(frozen=True)
class RetrievalRerankRequest:
    """Configuration bundle for embedding-based retrieval reranking.

    Attributes:
        combined: Ranked candidate tuples before reranking.
        query_vector: Dense query vector used for similarity scoring.
        embedder: Embedding runtime used to embed candidate text.
        limit: Requested result limit after clamping.
        rerank_top_n_default: Minimum candidate window size to rerank.
        rerank_text_chars: Maximum candidate text characters passed to the embedder.
    """

    combined: Sequence[tuple[float, RetrievalSearchCandidate]]
    query_vector: Sequence[float]
    embedder: Any
    limit: int
    rerank_top_n_default: int
    rerank_text_chars: int


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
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


def _minmax_normalize(values: Sequence[float]) -> list[float]:
    """Normalize ranking scores into the range from zero to one."""
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high <= low:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def normalized_score_map(ids: Sequence[str], scores: Sequence[float]) -> dict[str, float]:
    """Normalize a score list and map the results back to chunk IDs.

    Args:
        ids: Candidate identifiers aligned with the raw scores.
        scores: Raw scores to min-max normalize.

    Returns:
        A dictionary mapping each candidate ID to its normalized score.
    """
    return dict(zip(ids, _minmax_normalize(scores), strict=False))


def combine_candidate_scores(
    candidates: Mapping[str, RetrievalSearchCandidate],
    *,
    vec_ids: Sequence[str],
    vec_scores: Sequence[float],
    kw_ids: Sequence[str],
    kw_scores: Sequence[float],
    keyword_weight: float,
) -> list[tuple[float, RetrievalSearchCandidate]]:
    """Fuse normalized vector and keyword scores into one ranked candidate list.

    Args:
        candidates: Candidate records keyed by chunk ID.
        vec_ids: Candidate IDs returned by vector search.
        vec_scores: Raw vector scores aligned with `vec_ids`.
        kw_ids: Candidate IDs returned by BM25 search.
        kw_scores: Raw keyword scores aligned with `kw_ids`.
        keyword_weight: Relative weight applied to normalized BM25 scores.

    Returns:
        Ranked candidate tuples sorted by fused score descending.
    """
    vec_norm_by_id = normalized_score_map(vec_ids, vec_scores)
    kw_norm_by_id = normalized_score_map(kw_ids, kw_scores)

    combined: list[tuple[float, RetrievalSearchCandidate]] = []
    for chunk_id, item in candidates.items():
        vec_n = float(vec_norm_by_id.get(chunk_id, 0.0))
        kw_n = float(kw_norm_by_id.get(chunk_id, 0.0))
        combined_score = (1.0 - keyword_weight) * vec_n + (keyword_weight * kw_n)
        combined.append((combined_score, item))

    combined.sort(key=lambda item: item[0], reverse=True)
    return combined


def dedupe_ranked_candidates_by_parent(
    combined: Sequence[tuple[float, RetrievalSearchCandidate]],
) -> list[tuple[float, RetrievalSearchCandidate]]:
    """Keep only the highest-scoring child per parent context.

    Args:
        combined: Ranked candidate tuples of fused score and candidate payload.

    Returns:
        The first candidate for each parent or standalone chunk identifier.
    """
    deduped: list[tuple[float, RetrievalSearchCandidate]] = []
    seen_parent_keys: set[str] = set()
    for combined_score, item in combined:
        parent_key = str(item.get("parent_id") or item.get("id"))
        if parent_key in seen_parent_keys:
            continue
        seen_parent_keys.add(parent_key)
        deduped.append((combined_score, item))
    return deduped


def rerank_candidates(
    request: RetrievalRerankRequest,
) -> list[tuple[float, RetrievalSearchCandidate]]:
    """Rerank the configured candidate window with query/document vector similarity.

    Args:
        request: Typed rerank configuration for one search result set.

    Returns:
        Reranked candidates, or the original candidate order when embedding fails.
    """
    combined = list(request.combined)
    rerank_n = max(request.limit, request.limit * 3, request.rerank_top_n_default)
    top = combined[:rerank_n]
    texts = [
        str(item.get("text") or "")[: max(0, request.rerank_text_chars)] for _, item in top
    ]
    try:
        doc_vectors = [vector.tolist() for vector in request.embedder.embed(texts)]
        similarities = [
            cosine_similarity(request.query_vector, document_vector)
            for document_vector in doc_vectors
        ]
        similarity_scores = _minmax_normalize(similarities)
        reranked = list(zip(similarity_scores, top, strict=True))
        reranked.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in reranked] + combined[rerank_n:]
    except Exception:
        return combined


__all__ = [
    "RetrievalRerankRequest",
    "combine_candidate_scores",
    "cosine_similarity",
    "dedupe_ranked_candidates_by_parent",
    "normalized_score_map",
    "rerank_candidates",
]
