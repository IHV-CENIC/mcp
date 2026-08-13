"""Artifact-specific chunk builders for code, images, and video.

These helpers adapt source-specific records into the shared ``ChunkRecord`` envelope
used by the indexers and retrieval stack. Each builder is responsible only for
source preparation and field mapping; document-level chunk ID generation and common context
assembly stay in ``ihv.chunk_source`` and ``ihv.chunk_records``, while token-window grouping
lives in ``ihv.chunk_windowing``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, TypeVar

from ihv.chunk_models import (
    ChunkRecord,
    CodeSymbolRecord,
    ImageTextChunk,
    VideoTextSegment,
)
from ihv.chunk_records import build_chunk_records_for_document
from ihv.chunk_source import (
    ChunkDocumentContext,
    prepare_source_chunk_items,
    title_from_source_path,
)
from ihv.chunk_windowing import sliding_window_chunks_with_overlap


ChunkItemT = TypeVar("ChunkItemT")


def _chunk_prepared_items(
    prepared: tuple[list[ChunkItemT], ChunkDocumentContext] | None,
    *,
    last_modified: str,
    chunk_id_kind: str,
    build_fields: Callable[[ChunkItemT], dict[str, Any]],
) -> list[ChunkRecord]:
    """Build chunk records for one prepared source-backed item collection.

    Args:
        prepared: Prepared source items and their shared document context.
        last_modified: Last-modified timestamp propagated into each chunk record.
        chunk_id_kind: Stable namespace used when generating chunk IDs.
        build_fields: Callback that maps one prepared item into chunk-specific fields.

    Returns:
        Chunk records for the prepared items, or an empty list when no items were prepared.
    """
    if prepared is None:
        return []

    items, document = prepared
    return build_chunk_records_for_document(
        items,
        context=document,
        last_modified=last_modified,
        chunk_id_kind=chunk_id_kind,
        build_fields=build_fields,
    )


def _prepare_video_segment_groups(
    segments: Iterable[VideoTextSegment],
    *,
    target_tokens: int,
    overlap_tokens: int,
) -> tuple[list[list[VideoTextSegment]], ChunkDocumentContext] | None:
    """Prepare and group time-ordered video segments for chunk building.

    Args:
        segments: Transcript segments from one or more video sources.
        target_tokens: Approximate token budget for each grouped chunk.
        overlap_tokens: Token overlap preserved between adjacent groups.

    Returns:
        Grouped video segments plus their shared document context, or ``None`` when no segments
        were available after source preparation.
    """
    prepared = prepare_source_chunk_items(
        segments,
        get_source_path=lambda segment: segment.source_path,
        sort_key=lambda segment: (segment.t_start, segment.t_end),
    )
    if prepared is None:
        return None

    segments_list, document = prepared
    grouped_segments = sliding_window_chunks_with_overlap(
        segments_list,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
        get_tokens=lambda seg: len(seg.text.split()),
    )
    return grouped_segments, document


def chunk_code_symbols(
    symbols: Iterable[CodeSymbolRecord],
    *,
    last_modified: str,
    chunk_id_kind: str = "code",
) -> list[ChunkRecord]:
    """Convert code symbols into chunk records.

    Args:
        symbols: Code-symbol records extracted from one or more source files.
        last_modified: Last-modified timestamp stamped onto emitted chunk records.
        chunk_id_kind: Stable namespace used when generating chunk IDs.

    Returns:
        Chunk records suitable for indexing code-symbol retrieval content.
    """
    prepared = prepare_source_chunk_items(
        symbols,
        get_source_path=lambda symbol: symbol.source_path,
    )
    return _chunk_prepared_items(
        prepared,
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
    """Convert image-derived text into chunk records.

    Args:
        images: OCR or caption-like text snippets derived from images.
        last_modified: Last-modified timestamp stamped onto emitted chunk records.
        chunk_id_kind: Stable namespace used when generating chunk IDs.

    Returns:
        Chunk records suitable for indexing image-derived text.
    """
    prepared = prepare_source_chunk_items(
        images,
        get_source_path=lambda image: image.source_path,
    )
    return _chunk_prepared_items(
        prepared,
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
    """Chunk time-bounded video segments into chunk records.

    Args:
        segments: Video transcript segments to group into retrieval chunks.
        last_modified: Last-modified timestamp stamped onto emitted chunk records.
        target_tokens: Approximate token budget for each chunk.
        overlap_tokens: Token overlap preserved between adjacent chunks.
        chunk_id_kind: Stable namespace used when generating chunk IDs.

    Returns:
        Chunk records with merged text and aggregated time bounds for each grouped
        segment window.
    """
    prepared = _prepare_video_segment_groups(
        segments,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
    )
    if prepared is None:
        return []

    grouped_segments, document = prepared
    title = title_from_source_path(document.source_path)
    return _chunk_prepared_items(
        (grouped_segments, document),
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
