"""Result objects and builders shared by retrieval indexers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class IndexingPathResult:
    """Result of indexing one discovered source path.

    Attributes:
        status: Final disposition for the source path.
        doc_id: Persisted document identifier when one was produced.
        chunks: Number of chunks generated for the source path.
        error: Optional failure or skip reason stored in state.
        extra_fields: Additional state fields persisted alongside the standard result.
    """

    status: Literal["processed", "skipped", "failed"]
    doc_id: str | None
    chunks: int
    error: str | None = None
    extra_fields: dict[str, object] | None = None


def build_processed_result(
    *,
    chunks: Sequence[Any],
    doc_id: str | None = None,
    extra_fields: dict[str, object] | None = None,
) -> IndexingPathResult:
    """Convert indexed chunks into the standard processed-path result.

    Args:
        chunks: Indexed chunks persisted for the source path.
        doc_id: Optional explicit document identifier. When omitted, the first chunk's
            identifier is used when available.
        extra_fields: Additional state fields to persist with the result.

    Returns:
        A processed result containing the resolved document identifier and chunk count.
    """

    resolved_doc_id = doc_id
    if resolved_doc_id is None and chunks:
        resolved_doc_id = getattr(chunks[0], "doc_id", None)

    return IndexingPathResult(
        status="processed",
        doc_id=resolved_doc_id,
        chunks=len(chunks),
        extra_fields=extra_fields,
    )


def build_unprocessed_result(
    *,
    status: Literal["skipped", "failed"],
    error: str,
    doc_id: str | None = None,
    extra_fields: dict[str, object] | None = None,
) -> IndexingPathResult:
    """Build a standard skipped or failed result without indexed chunks.

    Args:
        status: Final unprocessed disposition selected by the caller.
        error: Failure or skip reason stored in incremental state.
        doc_id: Optional document identifier associated with the source path.
        extra_fields: Additional state fields to persist with the result.

    Returns:
        An unprocessed result with a zero chunk count and the supplied state fields.
    """

    return IndexingPathResult(
        status=status,
        doc_id=doc_id,
        chunks=0,
        error=error,
        extra_fields=extra_fields,
    )


__all__ = [
    "IndexingPathResult",
    "build_processed_result",
    "build_unprocessed_result",
]
