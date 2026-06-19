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
    """Convert indexed chunks into the standard processed-path result."""

    resolved_doc_id = doc_id
    if resolved_doc_id is None and chunks:
        resolved_doc_id = getattr(chunks[0], "doc_id", None)

    return IndexingPathResult(
        status="processed",
        doc_id=resolved_doc_id,
        chunks=len(chunks),
        extra_fields=extra_fields,
    )


def build_skipped_result(
    *,
    error: str,
    doc_id: str | None = None,
    extra_fields: dict[str, object] | None = None,
) -> IndexingPathResult:
    """Build the standard skipped-path result for extraction short-circuits."""

    return IndexingPathResult(
        status="skipped",
        doc_id=doc_id,
        chunks=0,
        error=error,
        extra_fields=extra_fields,
    )


def build_failed_result(
    *,
    error: str,
    doc_id: str | None = None,
    extra_fields: dict[str, object] | None = None,
) -> IndexingPathResult:
    """Build the standard failed-path result for unrecoverable per-file errors."""

    return IndexingPathResult(
        status="failed",
        doc_id=doc_id,
        chunks=0,
        error=error,
        extra_fields=extra_fields,
    )


__all__ = [
    "IndexingPathResult",
    "build_failed_result",
    "build_processed_result",
    "build_skipped_result",
]
