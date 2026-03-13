"""Chunking utilities for building retrieval-friendly records.

The indexers in this repo operate on a unified `ChunkRecord` schema. This module
provides helpers to:

- Normalize source paths and derive stable document/chunk IDs.
- Split page text into semantic-ish segments.
- Assemble segments into token-sized chunks with optional overlap.
- Convert extracted artifacts (code symbols, image OCR/captions) into chunks.

The chunk ID strategy uses UUIDv5 with a fixed namespace to make IDs stable
across re-index runs as long as the source path and chunk ordering are stable.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


_UUID_NAMESPACE = uuid.UUID("7c8a3a5e-6f1d-4d87-a269-2d2c4c88a7d5")


@dataclass(frozen=True)
class PageRecord:
    """A page of text extracted from a source document.

    This is the intermediate representation used by `chunk_pages`.

    Attributes:
        source_path: Path identifying the source document.
        page_number: 1-based page number.
        text: Extracted text content.
        title: Optional document title.
        authors: Optional author list.
        year: Optional publication/creation year.
        language: Optional language hint.
    """

    source_path: str
    page_number: int  # 1-based
    text: str
    title: str | None = None
    authors: list[str] | None = None
    year: int | None = None
    language: str | None = None


@dataclass(frozen=True)
class CodeSymbolRecord:
    """A code symbol converted into a chunkable record.

    Attributes:
        source_path: Path to the file containing the symbol.
        language: Programming language identifier (e.g., "python").
        module: Dotted module path when applicable.
        symbol_name: Name of the symbol.
        symbol_type: One of "function", "class", "method".
        line_start: 1-based starting line number.
        line_end: 1-based ending line number.
        text: Source code text for the symbol.
        repo_path: Optional path relative to the repo root.
    """

    source_path: str
    language: str
    module: str
    symbol_name: str
    symbol_type: str  # "function", "class", "method"
    line_start: int
    line_end: int
    text: str
    repo_path: str | None = None


@dataclass(frozen=True)
class ImageTextChunk:
    """A chunkable record derived from an image.

    Attributes:
        source_path: Path to the image.
        text: Combined extracted text (OCR) and generated caption.
        width: Image width in pixels.
        height: Image height in pixels.
        format: Image format (e.g., "JPEG").
        image_url: Optional URL/path reference for clients.
    """

    source_path: str
    text: str  # Combined OCR text and caption
    width: int
    height: int
    format: str
    image_url: str | None = None  # Optional URL/path reference


@dataclass(frozen=True)
class VideoTextSegment:
    """A time-bounded segment extracted from a video.

    Attributes:
        source_path: Path to the video file.
        t_start: Segment start time in seconds.
        t_end: Segment end time in seconds.
        text: Transcript, OCR, or caption text.
        frame_path: Optional keyframe image path.
    """

    source_path: str
    t_start: float
    t_end: float
    text: str
    frame_path: str | None = None


@dataclass(frozen=True)
class ChunkRecord:
    """The normalized chunk schema stored in Qdrant payloads.

    Attributes:
        chunk_id: Stable chunk identifier (UUIDv5 string).
        doc_id: Stable document identifier (UUIDv5 string).
        chunk_index: Chunk index within the document.
        source_path: Normalized path to the source artifact.
        title: Chunk title (often document title or symbol name).
        authors: Optional author list.
        year: Optional publication/creation year.
        language: Optional language hint.
        page_start: Inclusive start page (or line number for code).
        page_end: Inclusive end page (or line number for code).
        last_modified: ISO-8601 timestamp derived from the file mtime.
        text: Chunk text content.
        t_start: Optional start time in seconds (for video chunks).
        t_end: Optional end time in seconds (for video chunks).
    """

    chunk_id: str
    doc_id: str
    chunk_index: int
    source_path: str
    title: str
    authors: list[str] | None
    year: int | None
    language: str | None
    page_start: int
    page_end: int
    last_modified: str
    text: str
    t_start: float | None = None
    t_end: float | None = None


@dataclass(frozen=True)
class _Segment:
    page_number: int
    text: str
    tokens: int


def normalize_source_path(source_path: str) -> str:
    """Normalize a path into a stable POSIX-like identifier.

    This:
    - Replaces Windows path separators with `/`.
    - Strips surrounding whitespace.
    - Removes a leading `./`.

    Args:
        source_path: Raw input path.

    Returns:
        Normalized path string.
    """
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
    """Derive a stable UUIDv5 chunk ID with a logical kind.

    The `kind` is used to keep different chunk families (e.g., parent/child,
    code/image) from colliding when they share the same doc_id.

    Args:
        doc_id: Document ID.
        kind: Logical chunk type label.
        chunk_index: Index within that type.

    Returns:
        A UUIDv5 string.
    """
    safe_kind = (kind or "chunk").strip() or "chunk"
    return str(
        uuid.uuid5(
            _UUID_NAMESPACE,
            f"chunk:{safe_kind}:{doc_id}:{chunk_index}",
        )
    )


def estimate_tokens(text: str) -> int:
    """Estimate token count for chunk sizing.

    This uses a naive whitespace split. It's intentionally cheap and consistent
    across environments; callers should treat it as an approximation.
    """
    return len(text.split())


def split_into_segments(page_text: str, page_number: int) -> list[_Segment]:
    """Split a page into paragraph-like segments.

    The segmentation is based on double newlines. Each segment stores its token
    estimate so chunking can respect token targets.

    Args:
        page_text: Raw page text.
        page_number: 1-based page number for metadata.

    Returns:
        A list of segments with normalized whitespace.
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
    """Chunk a document's pages into approximately token-sized records.

    The algorithm:
    1) Converts each page into paragraph-like segments.
    2) Packs segments into chunks up to `target_tokens`.
    3) Optionally carries forward up to `overlap_tokens` of segments to the next
       chunk to preserve continuity.

    Args:
        pages: Page records for a single document.
        target_tokens: Target chunk size (approximate).
        overlap_tokens: Approximate overlap size between adjacent chunks.
        title: Document title to store in each chunk.
        authors: Optional author list.
        year: Optional year.
        language: Optional language.
        last_modified: ISO-8601 timestamp (typically from file mtime).
        chunk_id_kind: Logical kind label used for stable chunk IDs.

    Returns:
        List of chunk records in creation order.
    """
    pages_list = list(pages)
    if not pages_list:
        return []

    source_path = normalize_source_path(pages_list[0].source_path)
    doc_id = doc_id_for_source_path(source_path)

    segments: list[_Segment] = []
    for page in pages_list:
        segments.extend(split_into_segments(page.text, page.page_number))

    if not segments:
        return []

    chunks: list[ChunkRecord] = []
    chunk_segments: list[_Segment] = []
    chunk_tokens = 0
    chunk_index = 0

    def flush_chunk() -> list[_Segment]:
        nonlocal chunk_index
        nonlocal chunk_tokens

        if not chunk_segments:
            return []

        chunk_text = "\n\n".join(seg.text for seg in chunk_segments)
        page_start = min(seg.page_number for seg in chunk_segments)
        page_end = max(seg.page_number for seg in chunk_segments)

        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id_for_doc_kind(
                    doc_id,
                    kind=chunk_id_kind,
                    chunk_index=chunk_index,
                ),
                doc_id=doc_id,
                chunk_index=chunk_index,
                source_path=source_path,
                title=title,
                authors=authors,
                year=year,
                language=language,
                page_start=page_start,
                page_end=page_end,
                last_modified=last_modified,
                text=chunk_text,
            )
        )
        chunk_index += 1

        if overlap_tokens <= 0:
            return []

        carried: list[_Segment] = []
        carried_tokens = 0
        for seg in reversed(chunk_segments):
            if carried_tokens + seg.tokens > overlap_tokens and carried:
                break
            carried.append(seg)
            carried_tokens += seg.tokens

        chunk_tokens = sum(seg.tokens for seg in carried)

        return list(reversed(carried))

    for seg in segments:
        if not chunk_segments:
            chunk_segments.append(seg)
            chunk_tokens = seg.tokens
            continue

        if chunk_tokens + seg.tokens > target_tokens:
            chunk_segments = flush_chunk()

        chunk_segments.append(seg)
        chunk_tokens += seg.tokens

    flush_chunk()
    return chunks


def iso_utc_from_mtime(mtime_seconds: float) -> str:
    """Convert a UNIX mtime timestamp to an ISO-8601 UTC string."""
    return datetime.fromtimestamp(mtime_seconds, tz=timezone.utc).isoformat()


def title_from_source_path(source_path: str) -> str:
    """Derive a display title from a path (basename only)."""
    return Path(source_path).name


def chunk_code_symbols(
    symbols: Iterable[CodeSymbolRecord],
    *,
    last_modified: str,
    chunk_id_kind: str = "code",
) -> list[ChunkRecord]:
    """Convert code symbols into chunk records.

    Each symbol becomes its own chunk. Line ranges are stored in
    `page_start`/`page_end` so downstream systems can treat them uniformly.

    Args:
        symbols: Code symbol records.
        last_modified: ISO-8601 timestamp (typically from file mtime).
        chunk_id_kind: Logical kind label used for stable chunk IDs.

    Returns:
        A list of `ChunkRecord` items.
    """
    symbols_list = list(symbols)
    if not symbols_list:
        return []

    source_path = normalize_source_path(symbols_list[0].source_path)
    doc_id = doc_id_for_source_path(source_path)

    chunks: list[ChunkRecord] = []
    for chunk_index, symbol in enumerate(symbols_list):
        chunk_id = chunk_id_for_doc_kind(
            doc_id,
            kind=chunk_id_kind,
            chunk_index=chunk_index,
        )

        # For code symbols, page_start/page_end represent line numbers
        symbol_title = (
            f"{symbol.module}.{symbol.symbol_name}" if symbol.module else symbol.symbol_name
        )
        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id,
                doc_id=doc_id,
                chunk_index=chunk_index,
                source_path=source_path,
                title=symbol_title,
                authors=None,
                year=None,
                language=symbol.language,
                page_start=symbol.line_start,
                page_end=symbol.line_end,
                last_modified=last_modified,
                text=symbol.text,
            )
        )

    return chunks


def chunk_images(
    images: Iterable[ImageTextChunk],
    *,
    last_modified: str,
    chunk_id_kind: str = "image",
) -> list[ChunkRecord]:
    """Convert image-derived text into chunk records.

    Each image becomes a single chunk. Image dimensions/format are preserved
    on the input record; only the combined text is stored in the chunk.

    Args:
        images: Image text records.
        last_modified: ISO-8601 timestamp (typically from file mtime).
        chunk_id_kind: Logical kind label used for stable chunk IDs.

    Returns:
        A list of `ChunkRecord` items.
    """
    images_list = list(images)
    if not images_list:
        return []

    source_path = normalize_source_path(images_list[0].source_path)
    doc_id = doc_id_for_source_path(source_path)

    chunks: list[ChunkRecord] = []
    for chunk_index, img in enumerate(images_list):
        chunk_id = chunk_id_for_doc_kind(
            doc_id,
            kind=chunk_id_kind,
            chunk_index=chunk_index,
        )

        title = Path(img.source_path).name

        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id,
                doc_id=doc_id,
                chunk_index=chunk_index,
                source_path=source_path,
                title=title,
                authors=None,
                year=None,
                language=None,
                page_start=1,  # Images don't have pages
                page_end=1,
                last_modified=last_modified,
                text=img.text,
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

    source_path = normalize_source_path(segments_list[0].source_path)
    doc_id = doc_id_for_source_path(source_path)
    title = Path(source_path).name

    chunks: list[ChunkRecord] = []
    chunk_segments: list[VideoTextSegment] = []
    chunk_tokens = 0
    chunk_index = 0

    def flush_chunk() -> list[VideoTextSegment]:
        nonlocal chunk_index
        nonlocal chunk_tokens

        if not chunk_segments:
            return []

        chunk_text = "\n\n".join(seg.text for seg in chunk_segments)
        t_start = min(seg.t_start for seg in chunk_segments)
        t_end = max(seg.t_end for seg in chunk_segments)

        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id_for_doc_kind(
                    doc_id,
                    kind=chunk_id_kind,
                    chunk_index=chunk_index,
                ),
                doc_id=doc_id,
                chunk_index=chunk_index,
                source_path=source_path,
                title=title,
                authors=None,
                year=None,
                language=None,
                page_start=1,
                page_end=1,
                last_modified=last_modified,
                text=chunk_text,
                t_start=t_start,
                t_end=t_end,
            )
        )
        chunk_index += 1

        if overlap_tokens <= 0:
            return []

        carried: list[VideoTextSegment] = []
        carried_tokens = 0
        for seg in reversed(chunk_segments):
            seg_tokens = estimate_tokens(seg.text)
            if carried_tokens + seg_tokens > overlap_tokens and carried:
                break
            carried.append(seg)
            carried_tokens += seg_tokens

        chunk_tokens = sum(estimate_tokens(seg.text) for seg in carried)
        return list(reversed(carried))

    for seg in segments_list:
        seg_tokens = estimate_tokens(seg.text)
        if not chunk_segments:
            chunk_segments = [seg]
            chunk_tokens = seg_tokens
            continue

        if chunk_tokens + seg_tokens > target_tokens:
            chunk_segments = flush_chunk()

        chunk_segments.append(seg)
        chunk_tokens += seg_tokens

    flush_chunk()
    return chunks
