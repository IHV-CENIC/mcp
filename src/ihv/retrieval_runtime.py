"""Shared retrieval runtime for hybrid Qdrant search and fetch flows.

This module keeps the retrieval-specific orchestration used by the MCP server
in one place:

- optional BM25 refresh over Qdrant payload text
- dense and keyword score fusion
- optional reranking
- hierarchical child filtering, parent deduplication, and parent fetch
- path-prefix scoping for returned results
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence, TypedDict

from qdrant_client.http.models import FieldCondition, Filter, MatchValue

from ihv.bm25 import BM25Doc, BM25Index, minmax_normalize
from ihv.result_formatting import format_fetch_result, format_search_result


@dataclass(frozen=True)
class RetrievalRuntimeConfig:
    """Configuration for the retrieval runtime."""

    collection: str
    hybrid_enabled: bool = True
    bm25_refresh_seconds: int = 300
    keyword_weight: float = 0.35
    rerank_enabled: bool = False
    rerank_top_n_default: int = 24
    rerank_text_chars: int = 2000
    hierarchical_enabled: bool = True
    hierarchical_use_child_filter: bool = True
    allowed_path_prefixes: tuple[str, ...] = ()


def build_child_chunk_filter(
    *,
    hierarchical_enabled: bool,
    hierarchical_use_child_filter: bool,
) -> Filter | None:
    """Build the optional child-only filter for hierarchical retrieval."""
    if not hierarchical_enabled or not hierarchical_use_child_filter:
        return None
    return Filter(
        must=[
            FieldCondition(
                key="chunk_level",
                match=MatchValue(value="child"),
            )
        ]
    )


@dataclass(frozen=True)
class RetrievalPayloadFields:
    """Normalized Qdrant payload fields shared across retrieval code paths."""

    source_path: str
    title: str
    text: str
    parent_id: str | None
    page_start: Any
    page_end: Any


class RetrievalSearchCandidate(TypedDict):
    """Normalized search candidate fields shared across vector and keyword branches."""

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
    """Normalize the shared payload fields used by BM25, search, and fetch flows."""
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
    """Return the fetch-result URL field while preserving existing fallback order."""
    return str(payload.get("url") or source_path or fallback)


def build_bm25_doc_from_payload(
    *,
    point_id: Any,
    payload: dict[str, Any],
) -> BM25Doc | None:
    """Convert one Qdrant payload into a BM25 document when text is available."""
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
    """Build the normalized candidate shape shared by vector and keyword search flows."""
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
    """Return whether a retrieval result is allowed by prefix scope."""
    if not allowed_path_prefixes:
        return True
    return any(source_path.startswith(prefix) for prefix in allowed_path_prefixes)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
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
    """Normalize a score list and map the results back to chunk IDs."""
    return dict(zip(ids, minmax_normalize(list(scores)), strict=False))


@dataclass
class RetrievalRuntime:
    """Hybrid retrieval runtime shared by the MCP tool and HTTP handlers."""

    qdrant: Any
    embedder: Any
    config: RetrievalRuntimeConfig
    bm25_index: BM25Index | None = None
    bm25_built_at: float = 0.0

    def _maybe_build_bm25_index(self) -> BM25Index | None:
        """Build or reuse a BM25 index over stored payload text."""
        if not self.config.hybrid_enabled:
            return None

        now = time.time()
        if self.bm25_index is not None and (now - self.bm25_built_at) < max(
            5, self.config.bm25_refresh_seconds
        ):
            return self.bm25_index

        docs: list[BM25Doc] = []
        try:
            offset: Any = None
            scroll_filter = build_child_chunk_filter(
                hierarchical_enabled=self.config.hierarchical_enabled,
                hierarchical_use_child_filter=self.config.hierarchical_use_child_filter,
            )
            while True:
                points, next_offset = self.qdrant.scroll(
                    collection_name=self.config.collection,
                    limit=256,
                    with_payload=["text", "title", "source_path"],
                    with_vectors=False,
                    scroll_filter=scroll_filter,
                    offset=offset,
                )
                for point in points:
                    doc = build_bm25_doc_from_payload(
                        point_id=point.id,
                        payload=point.payload or {},
                    )
                    if doc is None:
                        continue
                    docs.append(doc)
                if next_offset is None:
                    break
                offset = next_offset
        except Exception:
            return self.bm25_index

        self.bm25_index = BM25Index(docs)
        self.bm25_built_at = now
        return self.bm25_index

    def _dedupe_by_parent(
        self,
        combined: list[tuple[float, RetrievalSearchCandidate]],
    ) -> list[tuple[float, RetrievalSearchCandidate]]:
        """Keep only the highest-scoring child per parent context."""
        deduped: list[tuple[float, RetrievalSearchCandidate]] = []
        seen_parent_keys: set[str] = set()
        for combined_score, item in combined:
            parent_key = str(item.get("parent_id") or item.get("id"))
            if parent_key in seen_parent_keys:
                continue
            seen_parent_keys.add(parent_key)
            deduped.append((combined_score, item))
        return deduped

    def _query_points_with_fallback(
        self,
        *,
        query_vector: list[float],
        query_filter: Filter | None,
        limit: int,
    ) -> Any | None:
        """Query Qdrant once with the preferred filter and then without it on failure."""
        query_filters = (query_filter, None) if query_filter is not None else (None,)
        for current_filter in query_filters:
            query_kwargs: dict[str, Any] = {
                "collection_name": self.config.collection,
                "query": query_vector,
                "limit": limit,
                "with_payload": True,
            }
            if current_filter is not None:
                query_kwargs["query_filter"] = current_filter
            try:
                return self.qdrant.query_points(**query_kwargs)
            except Exception:
                continue
        return None

    def _combine_candidate_scores(
        self,
        candidates: dict[str, RetrievalSearchCandidate],
        *,
        vec_ids: list[str],
        vec_scores: list[float],
        kw_ids: list[str],
        kw_scores: list[float],
    ) -> list[tuple[float, RetrievalSearchCandidate]]:
        """Fuse normalized vector and keyword scores into one ranked candidate list."""
        vec_norm_by_id = normalized_score_map(vec_ids, vec_scores)
        kw_norm_by_id = normalized_score_map(kw_ids, kw_scores)

        combined: list[tuple[float, RetrievalSearchCandidate]] = []
        for chunk_id, item in candidates.items():
            vec_n = float(vec_norm_by_id.get(chunk_id, 0.0))
            kw_n = float(kw_norm_by_id.get(chunk_id, 0.0))
            combined_score = (1.0 - self.config.keyword_weight) * vec_n + (
                self.config.keyword_weight * kw_n
            )
            combined.append((combined_score, item))

        combined.sort(key=lambda item: item[0], reverse=True)
        return combined

    def search_results(self, query: str, top_k: int) -> list[dict[str, str]]:
        """Run the configured retrieval pipeline and return lightweight results."""
        query_text = (query or "").strip()
        if not query_text:
            return []

        limit = max(1, min(int(top_k), 50))
        query_vector = next(iter(self.embedder.embed([query_text]))).tolist()
        query_filter = build_child_chunk_filter(
            hierarchical_enabled=self.config.hierarchical_enabled,
            hierarchical_use_child_filter=self.config.hierarchical_use_child_filter,
        )

        response = self._query_points_with_fallback(
            query_vector=query_vector,
            query_filter=query_filter,
            limit=limit,
        )
        if response is None:
            return []

        candidates: dict[str, RetrievalSearchCandidate] = {}
        vec_scores: list[float] = []
        vec_ids: list[str] = []
        for hit in response.points if response else []:
            payload = hit.payload or {}
            fields = normalize_payload_fields(payload)
            if not path_allowed(fields.source_path, self.config.allowed_path_prefixes):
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
            vec_ids.append(chunk_id)
            vec_scores.append(score)

        kw_index = self._maybe_build_bm25_index()
        kw_scores: list[float] = []
        kw_ids: list[str] = []
        if kw_index is not None:
            for doc, score in kw_index.search(query_text, limit=limit * 3):
                source_path = str(doc.url or "")
                if not path_allowed(source_path, self.config.allowed_path_prefixes):
                    continue
                chunk_id = doc.id
                existing = candidates.get(chunk_id)
                if existing is None:
                    candidates[chunk_id] = build_search_candidate(
                        chunk_id=chunk_id,
                        title=doc.title,
                        source_path=source_path,
                        text=doc.text,
                        kw_score=score,
                    )
                else:
                    existing["kw_score"] = float(score)
                kw_ids.append(chunk_id)
                kw_scores.append(float(score))

        combined = self._combine_candidate_scores(
            candidates,
            vec_ids=vec_ids,
            vec_scores=vec_scores,
            kw_ids=kw_ids,
            kw_scores=kw_scores,
        )

        if self.config.hierarchical_enabled and combined:
            combined = self._dedupe_by_parent(combined)

        if self.config.rerank_enabled and combined:
            rerank_n = max(limit, limit * 3, self.config.rerank_top_n_default)
            top = combined[:rerank_n]
            texts = [
                str(item.get("text") or "")[: max(0, self.config.rerank_text_chars)]
                for _, item in top
            ]
            try:
                doc_vectors = [vector.tolist() for vector in self.embedder.embed(texts)]
                similarities = [
                    cosine_similarity(query_vector, document_vector)
                    for document_vector in doc_vectors
                ]
                similarity_scores = minmax_normalize(similarities)
                reranked = list(zip(similarity_scores, top, strict=True))
                reranked.sort(key=lambda item: item[0], reverse=True)
                combined = [item[1] for item in reranked] + combined[rerank_n:]
            except Exception:
                pass

        return [
            format_search_result(
                chunk_id=item["id"],
                title=item["title"],
                url=item["url"],
            )
            for _, item in combined[:limit]
        ]

    def fetch_result(self, chunk_id: str) -> dict[str, Any] | None:
        """Fetch one chunk payload, preferring the parent payload when configured."""
        candidate_id = (chunk_id or "").strip()
        if not candidate_id:
            return None

        try:
            points = self.qdrant.retrieve(
                collection_name=self.config.collection,
                ids=[candidate_id],
                with_payload=True,
            )
        except Exception:
            return None

        if not points:
            return None

        payload = points[0].payload or {}
        parent_id = payload.get("parent_chunk_id")
        chunk_level = payload.get("chunk_level")

        if self.config.hierarchical_enabled and chunk_level == "child" and parent_id:
            try:
                parent_points = self.qdrant.retrieve(
                    collection_name=self.config.collection,
                    ids=[str(parent_id)],
                    with_payload=True,
                )
            except Exception:
                parent_points = []
            if parent_points and parent_points[0].payload:
                payload = parent_points[0].payload or {}
                candidate_id = str(parent_points[0].id)

        fields = normalize_payload_fields(payload, title_fallback=candidate_id)
        if not path_allowed(fields.source_path, self.config.allowed_path_prefixes):
            return None
        return format_fetch_result(
            chunk_id=candidate_id,
            title=fields.title,
            url=payload_result_url(payload, source_path=fields.source_path),
            source_path=fields.source_path,
            page_start=fields.page_start,
            page_end=fields.page_end,
            text=fields.text,
        )
