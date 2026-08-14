"""Refresh the BM25 cache used by the direct hybrid-search owner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ihv.bm25 import BM25Doc, BM25Index
from ihv.retrieval_filters import build_child_chunk_filter
from ihv.retrieval_payloads import normalize_payload_fields


@dataclass(frozen=True)
class BM25RefreshResult:
    """Report a BM25 refresh attempt and the cache selected for continued retrieval."""

    index: BM25Index | None
    refreshed: bool


def _build_bm25_doc_from_payload(
    *,
    point_id: Any,
    payload: dict[str, Any],
) -> BM25Doc | None:
    """Convert one stored payload into a BM25 document when text is available."""
    fields = normalize_payload_fields(payload)
    if not fields.text:
        return None
    return BM25Doc(
        id=str(point_id),
        title=fields.title,
        url=fields.source_path,
        text=fields.text,
    )


def refresh_bm25_index(
    qdrant: Any,
    *,
    collection: str,
    hierarchical_enabled: bool,
    hierarchical_use_child_filter: bool,
    fallback: BM25Index | None,
) -> BM25RefreshResult:
    """Build a BM25 index from Qdrant payload text, preserving a prior cache on failure.

    Args:
        qdrant: Qdrant client used to scroll stored chunk payloads.
        collection: Qdrant collection containing indexed chunks.
        hierarchical_enabled: Whether parent-child retrieval behavior is active.
        hierarchical_use_child_filter: Whether the refresh should include child chunks only.
        fallback: Previously built index to reuse when scrolling fails.

    Returns:
        A refresh result containing the newly built index or fallback and whether the refresh
        completed successfully.
    """

    docs: list[BM25Doc] = []
    try:
        offset: Any = None
        scroll_filter = build_child_chunk_filter(
            hierarchical_enabled=hierarchical_enabled,
            hierarchical_use_child_filter=hierarchical_use_child_filter,
        )
        while True:
            points, next_offset = qdrant.scroll(
                collection_name=collection,
                limit=256,
                with_payload=["text", "title", "source_path"],
                with_vectors=False,
                scroll_filter=scroll_filter,
                offset=offset,
            )
            for point in points:
                doc = _build_bm25_doc_from_payload(
                    point_id=point.id,
                    payload=point.payload or {},
                )
                if doc is not None:
                    docs.append(doc)
            if next_offset is None:
                break
            offset = next_offset
    except Exception:
        return BM25RefreshResult(index=fallback, refreshed=False)

    return BM25RefreshResult(index=BM25Index(docs), refreshed=True)


__all__ = ["BM25RefreshResult", "refresh_bm25_index"]
