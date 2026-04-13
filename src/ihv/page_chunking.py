"""Page-oriented text segmentation and chunk assembly helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ihv.chunk_models import ChunkRecord, PageRecord
from ihv.chunk_utils import (
    build_chunk_record,
    estimate_tokens,
    prepare_chunk_document,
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
    pages_list = list(pages)
    if not pages_list:
        return []

    document = prepare_chunk_document(pages_list[0].source_path)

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

    chunks: list[ChunkRecord] = []
    for chunk_index, chunk_segments in enumerate(grouped_segments):
        chunk_text = "\n\n".join(seg.text for seg in chunk_segments)
        page_start = min(seg.page_number for seg in chunk_segments)
        page_end = max(seg.page_number for seg in chunk_segments)
        chunks.append(
            build_chunk_record(
                context=document,
                chunk_index=chunk_index,
                title=title,
                last_modified=last_modified,
                text=chunk_text,
                chunk_id_kind=chunk_id_kind,
                authors=authors,
                year=year,
                language=language,
                page_start=page_start,
                page_end=page_end,
            )
        )
    return chunks


__all__ = ["chunk_pages", "split_into_segments"]
