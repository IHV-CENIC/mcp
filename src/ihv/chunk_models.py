"""Chunk record dataclasses shared across retrieval indexers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PageRecord:
    """A page of text extracted from a source document.

    Attributes:
        source_path: Stable source identifier for the originating document.
        page_number: 1-based page number within the source document.
        text: Extracted page text.
        title: Optional document title propagated from extraction metadata.
        authors: Optional author list propagated from extraction metadata.
        year: Optional publication year propagated from extraction metadata.
        language: Optional language hint propagated from extraction metadata.
    """

    source_path: str
    page_number: int
    text: str
    title: str | None = None
    authors: list[str] | None = None
    year: int | None = None
    language: str | None = None


@dataclass(frozen=True)
class CodeSymbolRecord:
    """A code symbol converted into a chunkable record.

    Attributes:
        source_path: Stable source identifier for the originating file.
        language: Source language for the symbol.
        module: Module or package name containing the symbol.
        symbol_name: Display name of the extracted symbol.
        symbol_type: Symbol kind such as function, class, or method.
        line_start: 1-based starting line for the symbol.
        line_end: 1-based ending line for the symbol.
        text: Extracted symbol text used for chunking and retrieval.
        repo_path: Optional repository-relative path for display or filtering.
    """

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
    """A chunkable record derived from an image.

    Attributes:
        source_path: Stable source identifier for the originating image.
        text: OCR or caption text extracted from the image.
        width: Image width in pixels.
        height: Image height in pixels.
        format: Image format label.
        image_url: Optional retrievable URL for the image.
    """

    source_path: str
    text: str
    width: int
    height: int
    format: str
    image_url: str | None = None


@dataclass(frozen=True)
class VideoTextSegment:
    """A time-bounded segment extracted from a video.

    Attributes:
        source_path: Stable source identifier for the originating video.
        t_start: Segment start time in seconds.
        t_end: Segment end time in seconds.
        text: Transcript text aligned to the time window.
        frame_path: Optional representative frame path for the segment.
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
        chunk_id: Stable chunk identifier.
        doc_id: Stable document identifier shared across sibling chunks.
        chunk_index: Zero-based chunk position within the source document.
        source_path: Stable source identifier for the originating artifact.
        title: Display title for the chunk.
        authors: Optional author list associated with the source artifact.
        year: Optional publication or capture year.
        language: Optional language associated with the chunk text.
        page_start: First page number covered by the chunk.
        page_end: Last page number covered by the chunk.
        last_modified: Last-modified timestamp copied from the source artifact.
        text: Chunk text indexed for retrieval.
        t_start: Optional start time for video-derived chunks.
        t_end: Optional end time for video-derived chunks.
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


__all__ = [
    "ChunkRecord",
    "CodeSymbolRecord",
    "ImageTextChunk",
    "PageRecord",
    "VideoTextSegment",
]
