"""Normalize stored payload fields shared by MCP retrieval flows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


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


__all__ = ["RetrievalPayloadFields", "normalize_payload_fields", "payload_result_url"]
