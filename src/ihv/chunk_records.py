"""Build canonical retrieval chunk records from prepared source contexts.

Source identity and item preparation belong to :mod:`ihv.chunk_source`. This module accepts
that context plus typed source-specific fields and owns construction of the shared
:class:`ihv.chunk_models.ChunkRecord` envelope used by paper, code, image, and video indexers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TypeVar

from ihv.chunk_models import ChunkRecord as _ChunkRecord
from ihv.chunk_source import ChunkDocumentContext as _ChunkDocumentContext
from ihv.chunk_source import chunk_id_for_document as _chunk_id_for_document


ChunkItemT = TypeVar("ChunkItemT")


@dataclass(frozen=True)
class ChunkRecordFields:
    """Hold source-specific fields for one canonical retrieval chunk.

    Attributes:
        title: Display title for the chunk.
        text: Chunk text used for retrieval.
        authors: Optional author list associated with the source artifact.
        year: Optional publication or capture year.
        language: Optional language associated with the chunk text.
        page_start: First page number covered by the chunk.
        page_end: Last page number covered by the chunk.
        t_start: Optional start time for video-derived chunks.
        t_end: Optional end time for video-derived chunks.
    """

    title: str
    text: str
    authors: list[str] | None = None
    year: int | None = None
    language: str | None = None
    page_start: int = 1
    page_end: int = 1
    t_start: float | None = None
    t_end: float | None = None


def build_chunk_records_for_document(
    items: Iterable[ChunkItemT],
    *,
    context: _ChunkDocumentContext,
    last_modified: str,
    build_fields: Callable[[ChunkItemT], ChunkRecordFields],
    chunk_id_kind: str = "chunk",
) -> list[_ChunkRecord]:
    """Build ordered chunk records for one prepared document context.

    Args:
        items: Ordered items to convert into chunk records.
        context: Shared document context for every produced chunk.
        last_modified: Source artifact timestamp stamped onto each chunk.
        build_fields: Callback supplying typed source-specific record fields.
        chunk_id_kind: Logical chunk-ID prefix for the built records.

    Returns:
        Normalized chunk records for the provided items.
    """

    records: list[_ChunkRecord] = []
    for chunk_index, item in enumerate(items):
        fields = build_fields(item)
        records.append(
            _ChunkRecord(
                chunk_id=_chunk_id_for_document(
                    context.doc_id,
                    kind=chunk_id_kind,
                    chunk_index=chunk_index,
                ),
                doc_id=context.doc_id,
                chunk_index=chunk_index,
                source_path=context.source_path,
                title=fields.title,
                authors=fields.authors,
                year=fields.year,
                language=fields.language,
                page_start=fields.page_start,
                page_end=fields.page_end,
                last_modified=last_modified,
                text=fields.text,
                t_start=fields.t_start,
                t_end=fields.t_end,
            )
        )
    return records


__all__ = ["ChunkRecordFields", "build_chunk_records_for_document"]
