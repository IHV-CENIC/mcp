"""Chunk record dataclasses shared across retrieval indexers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PageRecord:
    """A page of text extracted from a source document."""

    source_path: str
    page_number: int
    text: str
    title: str | None = None
    authors: list[str] | None = None
    year: int | None = None
    language: str | None = None


@dataclass(frozen=True)
class CodeSymbolRecord:
    """A code symbol converted into a chunkable record."""

    source_path: str
    language: str
    module: str
    symbol_name: str
    symbol_type: str
    line_start: int
    line_end: int
    text: str
    repo_path: str | None = None


@dataclass(frozen=True)
class ImageTextChunk:
    """A chunkable record derived from an image."""

    source_path: str
    text: str
    width: int
    height: int
    format: str
    image_url: str | None = None


@dataclass(frozen=True)
class VideoTextSegment:
    """A time-bounded segment extracted from a video."""

    source_path: str
    t_start: float
    t_end: float
    text: str
    frame_path: str | None = None


@dataclass(frozen=True)
class ChunkRecord:
    """The normalized chunk schema stored in Qdrant payloads."""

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


__all__ = [
    "ChunkRecord",
    "CodeSymbolRecord",
    "ImageTextChunk",
    "PageRecord",
    "VideoTextSegment",
]
