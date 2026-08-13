"""Build canonical retrieval chunk records from prepared source contexts.

Source identity and item preparation belong to :mod:`ihv.chunk_source`. This module accepts
that context and owns only construction of the shared :class:`ihv.chunk_models.ChunkRecord`
envelope used by paper, code, image, and video indexers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, TypeVar

from ihv.chunk_models import ChunkRecord as _ChunkRecord
from ihv.chunk_source import ChunkDocumentContext as _ChunkDocumentContext
from ihv.chunk_source import chunk_id_for_document as _chunk_id_for_document


ChunkItemT = TypeVar("ChunkItemT")


def build_chunk_record(
    *,
    context: _ChunkDocumentContext,
    chunk_index: int,
    title: str,
    last_modified: str,
    text: str,
    chunk_id_kind: str = "chunk",
    authors: list[str] | None = None,
    year: int | None = None,
    language: str | None = None,
    page_start: int = 1,
    page_end: int = 1,
    t_start: float | None = None,
    t_end: float | None = None,
) -> _ChunkRecord:
    """Build one normalized chunk record from a prepared document context.

    Args:
        context: Shared document context for the source artifact.
        chunk_index: Zero-based chunk position within the document.
        title: Display title for the chunk.
        last_modified: Last-modified timestamp stamped onto the chunk.
        text: Chunk text used for retrieval.
        chunk_id_kind: Logical chunk-ID namespace.
        authors: Optional author list associated with the source artifact.
        year: Optional publication or capture year.
        language: Optional language associated with the chunk text.
        page_start: First page number covered by the chunk.
        page_end: Last page number covered by the chunk.
        t_start: Optional start time for video-derived chunks.
        t_end: Optional end time for video-derived chunks.

    Returns:
        Normalized chunk record ready for payload conversion and indexing.
    """

    return _ChunkRecord(
        chunk_id=_chunk_id_for_document(
            context.doc_id,
            kind=chunk_id_kind,
            chunk_index=chunk_index,
        ),
        doc_id=context.doc_id,
        chunk_index=chunk_index,
        source_path=context.source_path,
        title=title,
        authors=authors,
        year=year,
        language=language,
        page_start=page_start,
        page_end=page_end,
        last_modified=last_modified,
        text=text,
        t_start=t_start,
        t_end=t_end,
    )


def build_chunk_records_for_document(
    items: Iterable[ChunkItemT],
    *,
    context: _ChunkDocumentContext,
    last_modified: str,
    build_fields: Callable[[ChunkItemT], dict[str, Any]],
    chunk_id_kind: str = "chunk",
) -> list[_ChunkRecord]:
    """Build ordered chunk records for one prepared document context.

    Args:
        items: Ordered items to convert into chunk records.
        context: Shared document context for every produced chunk.
        last_modified: Source artifact timestamp stamped onto each chunk.
        build_fields: Callback supplying the remaining ``build_chunk_record`` fields.
        chunk_id_kind: Logical chunk-ID prefix for the built records.

    Returns:
        Normalized chunk records for the provided items.
    """

    return [
        build_chunk_record(
            context=context,
            chunk_index=chunk_index,
            last_modified=last_modified,
            chunk_id_kind=chunk_id_kind,
            **build_fields(item),
        )
        for chunk_index, item in enumerate(items)
    ]


__all__ = ["build_chunk_record", "build_chunk_records_for_document"]
