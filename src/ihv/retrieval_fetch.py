"""Resolve parent-aware MCP fetch results from stored Qdrant payloads.

The hybrid retrieval runtime delegates its read-only fetch path here so cached
search/BM25 state stays separate from payload retrieval, parent promotion, and
path-scope enforcement.
"""

from __future__ import annotations

from typing import Any, Sequence

from ihv.retrieval_support import (
    normalize_payload_fields,
    path_allowed,
    payload_result_url,
)
from ihv.result_formatting import format_fetch_result


def fetch_retrieval_result(
    qdrant: Any,
    *,
    collection: str,
    hierarchical_enabled: bool,
    allowed_path_prefixes: Sequence[str],
    chunk_id: str,
) -> dict[str, Any] | None:
    """Fetch one payload and promote hierarchical children to their parent when available.

    Args:
        qdrant: Client exposing Qdrant's ``retrieve`` operation.
        collection: Collection containing the requested chunk.
        hierarchical_enabled: Whether child chunks should resolve to their parent payload.
        allowed_path_prefixes: Source-path prefixes allowed in the returned result.
        chunk_id: Requested chunk identifier.

    Returns:
        A formatted MCP fetch payload, or ``None`` when the identifier is empty,
        Qdrant cannot retrieve it, its payload is out of scope, or no point exists.
    """
    candidate_id = (chunk_id or "").strip()
    if not candidate_id:
        return None

    try:
        points = qdrant.retrieve(
            collection_name=collection,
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

    if hierarchical_enabled and chunk_level == "child" and parent_id:
        try:
            parent_points = qdrant.retrieve(
                collection_name=collection,
                ids=[str(parent_id)],
                with_payload=True,
            )
        except Exception:
            parent_points = []
        if parent_points and parent_points[0].payload:
            payload = parent_points[0].payload or {}
            candidate_id = str(parent_points[0].id)

    fields = normalize_payload_fields(payload, title_fallback=candidate_id)
    if not path_allowed(fields.source_path, allowed_path_prefixes):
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


__all__ = ["fetch_retrieval_result"]
