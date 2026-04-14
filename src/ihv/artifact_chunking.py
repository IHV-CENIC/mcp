"""Artifact-specific chunk builders for code, images, and video."""

from __future__ import annotations

from typing import Iterable

from ihv.chunk_models import (
    ChunkRecord,
    CodeSymbolRecord,
    ImageTextChunk,
    VideoTextSegment,
)
from ihv.chunk_utils import (
    build_chunk_records_for_document,
    prepare_source_chunk_items,
    sliding_window_chunks_with_overlap,
    title_from_source_path,
)


def chunk_code_symbols(
    symbols: Iterable[CodeSymbolRecord],
    *,
    last_modified: str,
    chunk_id_kind: str = "code",
) -> list[ChunkRecord]:
    """Convert code symbols into chunk records."""
    prepared = prepare_source_chunk_items(
        symbols,
        get_source_path=lambda symbol: symbol.source_path,
    )
    if prepared is None:
        return []

    symbols_list, document = prepared
    return build_chunk_records_for_document(
        symbols_list,
        context=document,
        last_modified=last_modified,
        chunk_id_kind=chunk_id_kind,
        build_fields=lambda symbol: {
            "title": (
                f"{symbol.module}.{symbol.symbol_name}"
                if symbol.module
                else symbol.symbol_name
            ),
            "text": symbol.text,
            "authors": None,
            "year": None,
            "language": symbol.language,
            "page_start": symbol.line_start,
            "page_end": symbol.line_end,
        },
    )


def chunk_images(
    images: Iterable[ImageTextChunk],
    *,
    last_modified: str,
    chunk_id_kind: str = "image",
) -> list[ChunkRecord]:
    """Convert image-derived text into chunk records."""
    prepared = prepare_source_chunk_items(
        images,
        get_source_path=lambda image: image.source_path,
    )
    if prepared is None:
        return []

    images_list, document = prepared
    return build_chunk_records_for_document(
        images_list,
        context=document,
        last_modified=last_modified,
        chunk_id_kind=chunk_id_kind,
        build_fields=lambda image: {
            "title": title_from_source_path(image.source_path),
            "text": image.text,
            "authors": None,
            "year": None,
            "language": None,
            "page_start": 1,
            "page_end": 1,
        },
    )


def chunk_video_segments(
    segments: Iterable[VideoTextSegment],
    *,
    last_modified: str,
    target_tokens: int,
    overlap_tokens: int,
    chunk_id_kind: str = "video",
) -> list[ChunkRecord]:
    """Chunk time-bounded video segments into chunk records."""
    prepared = prepare_source_chunk_items(
        segments,
        get_source_path=lambda segment: segment.source_path,
        sort_key=lambda segment: (segment.t_start, segment.t_end),
    )
    if prepared is None:
        return []

    segments_list, document = prepared
    title = title_from_source_path(document.source_path)

    grouped_segments = sliding_window_chunks_with_overlap(
        segments_list,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
        get_tokens=lambda seg: len(seg.text.split()),
    )

    return build_chunk_records_for_document(
        grouped_segments,
        context=document,
        last_modified=last_modified,
        chunk_id_kind=chunk_id_kind,
        build_fields=lambda chunk_segments: {
            "title": title,
            "text": "\n\n".join(seg.text for seg in chunk_segments),
            "authors": None,
            "year": None,
            "language": None,
            "page_start": 1,
            "page_end": 1,
            "t_start": min(seg.t_start for seg in chunk_segments),
            "t_end": max(seg.t_end for seg in chunk_segments),
        },
    )


__all__ = ["chunk_code_symbols", "chunk_images", "chunk_video_segments"]
