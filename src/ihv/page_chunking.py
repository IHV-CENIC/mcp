"""Page-oriented text segmentation and chunk assembly helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ihv.chunk_models import ChunkRecord, PageRecord
from ihv.chunk_utils import (
    build_chunk_records_for_document,
    estimate_tokens,
    prepare_source_chunk_items,
    sliding_window_chunks_with_overlap,
)


@dataclass(frozen=True)
class _Segment:
    """Page segment annotated with its source page number and token estimate."""

    page_number: int
    text: str
    tokens: int


def split_into_segments(page_text: str, page_number: int) -> list[_Segment]:
    """Split a page into paragraph-like segments using double newlines."""
    raw_parts = page_text.replace("\r\n", "\n").split("\n\n")
    segments: list[_Segment] = []
    for part in raw_parts:
        cleaned = " ".join(part.split())
        if cleaned:
            segments.append(
                _Segment(
                    page_number=page_number,
                    text=cleaned,
                    tokens=estimate_tokens(cleaned),
                )
            )
    return segments


def chunk_pages(
    pages: Iterable[PageRecord],
    *,
    target_tokens: int,
    overlap_tokens: int,
    title: str,
    authors: list[str] | None = None,
    year: int | None = None,
    language: str | None = None,
    last_modified: str,
    chunk_id_kind: str = "chunk",
) -> list[ChunkRecord]:
    """Chunk a document's pages into approximately token-sized records."""
    prepared = prepare_source_chunk_items(
        pages,
        get_source_path=lambda page: page.source_path,
    )
    if prepared is None:
        return []

    pages_list, document = prepared

    segments: list[_Segment] = []
    for page in pages_list:
        segments.extend(split_into_segments(page.text, page.page_number))

    if not segments:
        return []

    grouped_segments = sliding_window_chunks_with_overlap(
        segments,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
        get_tokens=lambda seg: seg.tokens,
    )

    return build_chunk_records_for_document(
        grouped_segments,
        context=document,
        last_modified=last_modified,
        chunk_id_kind=chunk_id_kind,
        build_fields=lambda chunk_segments: {
            "title": title,
            "text": "\n\n".join(seg.text for seg in chunk_segments),
            "authors": authors,
            "year": year,
            "language": language,
            "page_start": min(seg.page_number for seg in chunk_segments),
            "page_end": max(seg.page_number for seg in chunk_segments),
        },
    )


__all__ = ["chunk_pages", "split_into_segments"]
