"""Shared path, token, chunk-record, timestamp, and chunk-id helpers."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar

from ihv.chunk_models import ChunkRecord


_UUID_NAMESPACE = uuid.UUID("7c8a3a5e-6f1d-4d87-a269-2d2c4c88a7d5")
SegmentT = TypeVar("SegmentT")


@dataclass(frozen=True)
class ChunkDocumentContext:
    """Normalized source-path context shared by chunk builders."""

    source_path: str
    doc_id: str


def normalize_source_path(source_path: str) -> str:
    """Normalize a path into a stable POSIX-like identifier."""
    normalized = source_path.replace("\\", "/").strip()
    if normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def doc_id_for_source_path(source_path: str) -> str:
    """Derive a stable UUIDv5 document ID for a source path."""
    normalized = normalize_source_path(source_path)
    return str(uuid.uuid5(_UUID_NAMESPACE, f"doc:{normalized}"))


def chunk_id_for_doc(doc_id: str, chunk_index: int) -> str:
    """Derive a stable UUIDv5 chunk ID from a doc ID and chunk index."""
    return str(uuid.uuid5(_UUID_NAMESPACE, f"chunk:{doc_id}:{chunk_index}"))


def chunk_id_for_doc_kind(doc_id: str, *, kind: str, chunk_index: int) -> str:
    """Derive a stable UUIDv5 chunk ID with a logical kind."""
    safe_kind = (kind or "chunk").strip() or "chunk"
    return str(uuid.uuid5(_UUID_NAMESPACE, f"chunk:{safe_kind}:{doc_id}:{chunk_index}"))


def prepare_chunk_document(source_path: str) -> ChunkDocumentContext:
    """Normalize a source path once and derive its stable document identifier."""
    normalized_source_path = normalize_source_path(source_path)
    return ChunkDocumentContext(
        source_path=normalized_source_path,
        doc_id=doc_id_for_source_path(normalized_source_path),
    )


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
    """Build one normalized chunk record from shared document context."""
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


def estimate_tokens(text: str) -> int:
    """Estimate token count for chunk sizing via cheap whitespace splitting."""
    return len(text.split())


def iso_utc_from_mtime(mtime_seconds: float) -> str:
    """Convert a UNIX mtime timestamp to an ISO-8601 UTC string."""
    return datetime.fromtimestamp(mtime_seconds, tz=timezone.utc).isoformat()


def title_from_source_path(source_path: str) -> str:
    """Derive a display title from a path basename."""
    return Path(source_path).name


def sliding_window_chunks_with_overlap(
    segments: Iterable[SegmentT],
    *,
    target_tokens: int,
    overlap_tokens: int,
    get_tokens: Callable[[SegmentT], int],
) -> list[list[SegmentT]]:
    """Group ordered segments into token-targeted windows with token overlap carry-forward."""
    segments_list = list(segments)
    if not segments_list:
        return []

    grouped_segments: list[list[SegmentT]] = []
    current_segments: list[SegmentT] = []
    current_tokens = 0

    def flush_current() -> list[SegmentT]:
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
    "chunk_id_for_doc",
    "chunk_id_for_doc_kind",
    "doc_id_for_source_path",
    "estimate_tokens",
    "iso_utc_from_mtime",
    "normalize_source_path",
    "prepare_chunk_document",
    "sliding_window_chunks_with_overlap",
    "title_from_source_path",
]
