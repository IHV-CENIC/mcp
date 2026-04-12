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
    build_chunk_record,
    prepare_chunk_document,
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
    symbols_list = list(symbols)
    if not symbols_list:
        return []

    document = prepare_chunk_document(symbols_list[0].source_path)

    chunks: list[ChunkRecord] = []
    for chunk_index, symbol in enumerate(symbols_list):
        symbol_title = (
            f"{symbol.module}.{symbol.symbol_name}" if symbol.module else symbol.symbol_name
        )
        chunks.append(
            build_chunk_record(
                context=document,
                chunk_index=chunk_index,
                title=symbol_title,
                last_modified=last_modified,
                text=symbol.text,
                chunk_id_kind=chunk_id_kind,
                authors=None,
                year=None,
                language=symbol.language,
                page_start=symbol.line_start,
                page_end=symbol.line_end,
            )
        )

    return chunks


def chunk_images(
    images: Iterable[ImageTextChunk],
    *,
    last_modified: str,
    chunk_id_kind: str = "image",
) -> list[ChunkRecord]:
    """Convert image-derived text into chunk records."""
    images_list = list(images)
    if not images_list:
        return []

    document = prepare_chunk_document(images_list[0].source_path)

    chunks: list[ChunkRecord] = []
    for chunk_index, img in enumerate(images_list):
        chunks.append(
            build_chunk_record(
                context=document,
                chunk_index=chunk_index,
                title=title_from_source_path(img.source_path),
                last_modified=last_modified,
                text=img.text,
                chunk_id_kind=chunk_id_kind,
                authors=None,
                year=None,
                language=None,
                page_start=1,
                page_end=1,
            )
        )

    return chunks


def chunk_video_segments(
    segments: Iterable[VideoTextSegment],
    *,
    last_modified: str,
    target_tokens: int,
    overlap_tokens: int,
    chunk_id_kind: str = "video",
) -> list[ChunkRecord]:
    """Chunk time-bounded video segments into chunk records."""
    segments_list = sorted(list(segments), key=lambda seg: (seg.t_start, seg.t_end))
    if not segments_list:
        return []

    document = prepare_chunk_document(segments_list[0].source_path)
    title = title_from_source_path(document.source_path)

    grouped_segments = sliding_window_chunks_with_overlap(
        segments_list,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
        get_tokens=lambda seg: len(seg.text.split()),
    )

    chunks: list[ChunkRecord] = []
    for chunk_index, chunk_segments in enumerate(grouped_segments):
        chunk_text = "\n\n".join(seg.text for seg in chunk_segments)
        t_start = min(seg.t_start for seg in chunk_segments)
        t_end = max(seg.t_end for seg in chunk_segments)
        chunks.append(
            build_chunk_record(
                context=document,
                chunk_index=chunk_index,
                title=title,
                last_modified=last_modified,
                text=chunk_text,
                chunk_id_kind=chunk_id_kind,
                authors=None,
                year=None,
                language=None,
                page_start=1,
                page_end=1,
                t_start=t_start,
                t_end=t_end,
            )
        )
    return chunks


__all__ = ["chunk_code_symbols", "chunk_images", "chunk_video_segments"]
