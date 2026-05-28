"""Shared path, token, chunk-record, timestamp, and chunk-id helpers."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from ihv.chunk_models import ChunkRecord


_UUID_NAMESPACE = uuid.UUID("7c8a3a5e-6f1d-4d87-a269-2d2c4c88a7d5")
SegmentT = TypeVar("SegmentT")
SourceItemT = TypeVar("SourceItemT")
ChunkItemT = TypeVar("ChunkItemT")


@dataclass(frozen=True)
class ChunkDocumentContext:
    """Normalized source-path context shared by chunk builders.

    Attributes:
        source_path: Stable normalized source identifier.
        doc_id: Stable document identifier derived from ``source_path``.
    """

    source_path: str
    doc_id: str


def normalize_source_path(source_path: str) -> str:
    """Normalize a path into a stable POSIX-like identifier.

    Args:
        source_path: Raw source path or URI-like identifier.

    Returns:
        Normalized path using forward slashes and no leading ``./`` prefix.
    """
    normalized = source_path.replace("\\", "/").strip()
    if normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def doc_id_for_source_path(source_path: str) -> str:
    """Derive a stable UUIDv5 document ID for a source path.

    Args:
        source_path: Raw or normalized source path.

    Returns:
        Stable UUIDv5 document identifier for the normalized path.
    """
    normalized = normalize_source_path(source_path)
    return str(uuid.uuid5(_UUID_NAMESPACE, f"doc:{normalized}"))


def chunk_id_for_doc(doc_id: str, chunk_index: int) -> str:
    """Derive a stable UUIDv5 chunk ID from a doc ID and chunk index.

    Args:
        doc_id: Stable document identifier.
        chunk_index: Zero-based chunk position within the document.

    Returns:
        Stable UUIDv5 chunk identifier.
    """
    return str(uuid.uuid5(_UUID_NAMESPACE, f"chunk:{doc_id}:{chunk_index}"))


def chunk_id_for_doc_kind(doc_id: str, *, kind: str, chunk_index: int) -> str:
    """Derive a stable UUIDv5 chunk ID with a logical kind.

    Args:
        doc_id: Stable document identifier.
        kind: Logical chunk namespace such as ``code`` or ``video``.
        chunk_index: Zero-based chunk position within the document.

    Returns:
        Stable UUIDv5 chunk identifier namespaced by ``kind``.
    """
    safe_kind = (kind or "chunk").strip() or "chunk"
    return str(uuid.uuid5(_UUID_NAMESPACE, f"chunk:{safe_kind}:{doc_id}:{chunk_index}"))


def prepare_chunk_document(source_path: str) -> ChunkDocumentContext:
    """Normalize a source path once and derive its stable document identifier.

    Args:
        source_path: Raw source path or URI-like identifier.

    Returns:
        Shared document context reused by chunk builders for the same source path.
    """
    normalized_source_path = normalize_source_path(source_path)
    return ChunkDocumentContext(
        source_path=normalized_source_path,
        doc_id=doc_id_for_source_path(normalized_source_path),
    )


def prepare_source_chunk_items(
    items: Iterable[SourceItemT],
    *,
    get_source_path: Callable[[SourceItemT], str],
    sort_key: Callable[[SourceItemT], Any] | None = None,
) -> tuple[list[SourceItemT], ChunkDocumentContext] | None:
    """Materialize ordered source-backed items and derive their shared document context.

    Args:
        items: Source-backed items that will become chunk records.
        get_source_path: Callback that extracts the shared source path from an item.
        sort_key: Optional key used to order the materialized items before chunking.

    Returns:
        A tuple of the materialized items and their shared document context, or ``None`` when
        no items were provided.
    """
    items_list = list(items)
    if sort_key is not None:
        items_list.sort(key=sort_key)
    if not items_list:
        return None
    return items_list, prepare_chunk_document(get_source_path(items_list[0]))


def build_chunk_record(
    *,
    context: ChunkDocumentContext,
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
) -> ChunkRecord:
    """Build one normalized chunk record from shared document context.

    Args:
        context: Shared document context for the source artifact.
        chunk_index: Zero-based chunk position within the document.
        title: Display title for the chunk.
        last_modified: Last-modified timestamp to stamp onto the chunk.
        text: Chunk text used for retrieval.
        chunk_id_kind: Logical chunk-id namespace.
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
    return ChunkRecord(
        chunk_id=chunk_id_for_doc_kind(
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
    context: ChunkDocumentContext,
    last_modified: str,
    build_fields: Callable[[ChunkItemT], dict[str, Any]],
    chunk_id_kind: str = "chunk",
) -> list[ChunkRecord]:
    """Build chunk records for one prepared document context from ordered items.

    Args:
        items: Ordered items to convert into chunk records.
        context: Shared document context for every produced chunk.
        last_modified: Source artifact timestamp to stamp onto each chunk.
        build_fields: Callback that supplies the remaining ``build_chunk_record`` fields.
        chunk_id_kind: Logical chunk-id prefix to use for the built records.

    Returns:
        The normalized chunk records for the provided items.
    """
    chunks: list[ChunkRecord] = []
    for chunk_index, item in enumerate(items):
        chunks.append(
            build_chunk_record(
                context=context,
                chunk_index=chunk_index,
                last_modified=last_modified,
                chunk_id_kind=chunk_id_kind,
                **build_fields(item),
            )
        )
    return chunks


def estimate_tokens(text: str) -> int:
    """Estimate token count for chunk sizing via cheap whitespace splitting.

    Args:
        text: Input text to size.

    Returns:
        Approximate token count based on whitespace-delimited words.
    """
    return len(text.split())


def iso_utc_from_mtime(mtime_seconds: float) -> str:
    """Convert a UNIX mtime timestamp to an ISO-8601 UTC string.

    Args:
        mtime_seconds: UNIX timestamp in seconds.

    Returns:
        ISO-8601 UTC timestamp string.
    """
    return datetime.fromtimestamp(mtime_seconds, tz=timezone.utc).isoformat()


def title_from_source_path(source_path: str) -> str:
    """Derive a display title from a path basename.

    Args:
        source_path: Source path or URI-like identifier.

    Returns:
        Basename-style display title derived from the source path.
    """
    return Path(source_path).name


def sliding_window_chunks_with_overlap(
    segments: Iterable[SegmentT],
    *,
    target_tokens: int,
    overlap_tokens: int,
    get_tokens: Callable[[SegmentT], int],
) -> list[list[SegmentT]]:
    """Group ordered segments into token-targeted windows with overlap carry-forward.

    Args:
        segments: Ordered segment-like items to group.
        target_tokens: Approximate token budget per window.
        overlap_tokens: Token budget to carry forward between adjacent windows.
        get_tokens: Callback that returns the token count for one segment.

    Returns:
        Ordered groups of segments suitable for chunk assembly.
    """
    segments_list = list(segments)
    if not segments_list:
        return []

    grouped_segments: list[list[SegmentT]] = []
    current_segments: list[SegmentT] = []
    current_tokens = 0

    def flush_current() -> list[SegmentT]:
        """Flush the current window and return any overlap-carried segments."""
        nonlocal current_tokens

        if not current_segments:
            return []

        grouped_segments.append(list(current_segments))
        if overlap_tokens <= 0:
            current_tokens = 0
            return []

        carried: list[SegmentT] = []
        carried_tokens = 0
        for segment in reversed(current_segments):
            segment_tokens = get_tokens(segment)
            if carried_tokens + segment_tokens > overlap_tokens and carried:
                break
            carried.append(segment)
            carried_tokens += segment_tokens

        current_tokens = carried_tokens
        return list(reversed(carried))

    for segment in segments_list:
        segment_tokens = get_tokens(segment)
        if not current_segments:
            current_segments = [segment]
            current_tokens = segment_tokens
            continue

        if current_tokens + segment_tokens > target_tokens:
            current_segments = flush_current()

        current_segments.append(segment)
        current_tokens += segment_tokens

    flush_current()
    return grouped_segments


__all__ = [
    "ChunkDocumentContext",
    "build_chunk_record",
    "build_chunk_records_for_document",
    "chunk_id_for_doc",
    "chunk_id_for_doc_kind",
    "doc_id_for_source_path",
    "estimate_tokens",
    "iso_utc_from_mtime",
    "normalize_source_path",
    "prepare_chunk_document",
    "prepare_source_chunk_items",
    "sliding_window_chunks_with_overlap",
    "title_from_source_path",
]
