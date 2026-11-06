"""Build ordered retrieval chunks from complete PDF paragraph segments.

The paper indexer and page-JSONL command supply document metadata. Shared source
identity and token windowing retain their own owners. Token counts estimate
whitespace-delimited words; complete paragraphs are never truncated to fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ihv.chunk_models import ChunkRecord, PageRecord
from ihv.chunk_records import ChunkRecordFields, build_chunk_records_for_document
from ihv.chunk_source import prepare_source_chunk_items
from ihv.chunk_windowing import estimate_tokens, sliding_window_chunks_with_overlap


@dataclass(frozen=True)
class _Segment:
    """Page segment annotated with its source page number and token estimate."""

    page_number: int
    text: str
    tokens: int


def split_into_segments(page_text: str, page_number: int) -> list[_Segment]:
    """Split a page at double newlines and normalize each paragraph's whitespace.

    Args:
        page_text: Raw text extracted from one page.
        page_number: 1-based page number associated with the text.

    Returns:
        Cleaned paragraph-like segments annotated with the source page number and token counts.
    """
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
    """Chunk one ordered page sequence with paragraph-level overlap.

    Materialize pages and take the document identity from the first page.
    Keep input order and omit empty paragraphs. Complete segments and carried
    overlap can exceed the token target. Page bounds use each window's minimum
    and maximum page numbers. Source identities are not checked across pages.

    Args:
        pages: Page records belonging to one logical document.
        target_tokens: Approximate token budget for each chunk.
        overlap_tokens: Token overlap preserved between adjacent chunks.
        title: Human-readable document title stamped onto each chunk.
        authors: Optional author list copied into each chunk record.
        year: Optional publication year copied into each chunk record.
        language: Optional language copied into each chunk record.
        last_modified: Last-modified timestamp stamped onto each chunk record.
        chunk_id_kind: Stable namespace used when generating chunk IDs.

    Returns:
        Chunk records with merged segment text and page-range metadata.
    """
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
        build_fields=lambda chunk_segments: ChunkRecordFields(
            title=title,
            text="\n\n".join(seg.text for seg in chunk_segments),
            authors=authors,
            year=year,
            language=language,
            page_start=min(seg.page_number for seg in chunk_segments),
            page_end=max(seg.page_number for seg in chunk_segments),
        ),
    )


__all__ = ["chunk_pages", "split_into_segments"]
