"""Qdrant payload builders for indexed content chunks.

The helpers in this module own the shared payload defaults used by both direct indexers and
JSONL point generation. They accept dataclass chunk records emitted by runtime indexers and
mapping records loaded from chunk JSONL so every path writes the same ``doc_type`` and ``path``
fields before content-specific metadata is added.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class PaperPayloadFactoryRequest:
    """Configuration bundle for paper chunk payload builders.

    Attributes:
        level: Hierarchy level, either ``"parent"`` or ``"child"``.
        target_tokens: Child-chunk token target.
        parent_target_tokens: Optional parent-chunk token target.
        resolve_parent_chunk_id: Optional callback that resolves a parent chunk ID
            for children.
    """

    level: Literal["parent", "child"]
    target_tokens: int
    parent_target_tokens: int | None = None
    resolve_parent_chunk_id: Callable[[Any], str | None] | None = None


@dataclass(frozen=True)
class ImagePayloadFactoryRequest:
    """Configuration bundle for image chunk payload builders.

    Attributes:
        image_url: Retrievable URL for the source image.
        width: Image width in pixels.
        height: Image height in pixels.
        image_format: Optional image format label.
    """

    image_url: str
    width: int
    height: int
    image_format: str | None


@dataclass(frozen=True)
class VideoPayloadFactoryRequest:
    """Configuration bundle for video chunk payload builders.

    Attributes:
        video_url: Retrievable URL for the source video.
    """

    video_url: str


@dataclass(frozen=True)
class ChunkPayloadRequest:
    """Configuration bundle for one shared base chunk payload.

    The base builder accepts the two chunk shapes used by the MCP indexing flow: dataclass
    records emitted by direct runtime indexers and JSONL mapping records loaded by point-file
    generation scripts. The caller supplies the retrieval document type and any path or
    metadata overrides that should be merged after the chunk's own fields.

    Attributes:
        chunk: Normalized dataclass, mapping, or object with public attributes.
        doc_type: Retrieval document type label written into the payload.
        path: Optional override for the payload path field.
        extra_fields: Optional extra payload fields to merge on top of the base chunk data.
    """

    chunk: Any
    doc_type: str
    path: str | None = None
    extra_fields: dict[str, object] | None = None


def build_chunk_payload(request: ChunkPayloadRequest) -> dict[str, object]:
    """Build the shared base payload for one indexed chunk.

    The returned payload drops the Qdrant point ID field because point identifiers are passed
    separately to Qdrant. It then fills missing ``doc_type`` and ``path`` defaults and applies
    caller-specific extra fields last, which lets image, video, paper, and JSONL point writers
    share one payload contract.

    Args:
        request: Typed base payload configuration.

    Returns:
        Mutable payload dictionary ready to send to Qdrant.

    Examples:
        >>> build_chunk_payload(
        ...     ChunkPayloadRequest(
        ...         chunk={"chunk_id": "c1", "source_path": "papers/a.pdf", "text": "x"},
        ...         doc_type="paper",
        ...     )
        ... )["path"]
        'papers/a.pdf'
    """
    payload = _chunk_payload_dict(request.chunk)
    payload.pop("chunk_id", None)
    payload.setdefault("doc_type", request.doc_type)
    payload.setdefault("path", request.path or payload.get("source_path", ""))
    if request.extra_fields:
        payload.update(request.extra_fields)
    return payload


def _chunk_payload_dict(chunk: Any) -> dict[str, object]:
    """Return a mutable payload dictionary for supported chunk record shapes.

    Mapping records are copied as-is for JSONL inputs, dataclass records are converted with
    ``asdict()``, and object chunks fall back to their public instance attributes.

    Args:
        chunk: Chunk-like record from a direct indexer or JSONL point-generation input.

    Returns:
        Mutable payload field dictionary copied from the supplied chunk record.
    """
    if isinstance(chunk, Mapping):
        return dict(chunk)
    if is_dataclass(chunk) and not isinstance(chunk, type):
        return asdict(chunk)
    return dict(vars(chunk))


def build_paper_payload_factory(
    request: PaperPayloadFactoryRequest,
) -> Callable[[Any], dict[str, object]]:
    """Build paper-specific payloads for parent or child chunks.

    Direct paper indexers use this factory when writing parent or child chunks directly to
    Qdrant. JSONL point generation uses :func:`build_chunk_payload` instead because its input
    records already contain flattened chunk fields and do not need hierarchy resolution.

    Args:
        request: Typed paper payload configuration.

    Returns:
        Payload builder for paper chunks at the requested hierarchy level.

    Raises:
        ValueError: If ``level`` is not ``"parent"`` or ``"child"``.
    """
    if request.level not in {"parent", "child"}:
        raise ValueError("level must be 'parent' or 'child'")

    chunk_target_tokens = (
        int(request.parent_target_tokens or 0)
        if request.level == "parent"
        else int(request.target_tokens)
    )

    def _build_payload(chunk: Any) -> dict[str, object]:
        """Build a paper-chunk payload with hierarchy level and parent linkage."""
        payload = build_chunk_payload(
            ChunkPayloadRequest(
                chunk=chunk,
                doc_type="paper",
                extra_fields={
                    "chunk_level": request.level,
                    "chunk_target_tokens": chunk_target_tokens,
                },
            )
        )
        payload["parent_chunk_id"] = (
            getattr(chunk, "chunk_id", None)
            if request.level == "parent"
            else (
                request.resolve_parent_chunk_id(chunk)
                if request.resolve_parent_chunk_id is not None
                else None
            )
        )
        return payload

    return _build_payload


def build_code_payload_factory() -> Callable[[Any], dict[str, object]]:
    """Build code-specific payloads with module, symbol, and line metadata."""

    def _build_payload(chunk: Any) -> dict[str, object]:
        """Build a code-chunk payload with module name, symbol name, and line range."""
        payload = build_chunk_payload(
            ChunkPayloadRequest(
                chunk=chunk,
                doc_type="code",
            )
        )
        symbol_title = getattr(chunk, "title", "") or ""
        if "." in symbol_title:
            module_name, symbol_name = symbol_title.rsplit(".", maxsplit=1)
        else:
            module_name, symbol_name = "", symbol_title
        payload["module"] = module_name
        payload["symbol_name"] = symbol_name
        payload["line_start"] = getattr(chunk, "page_start", None)
        payload["line_end"] = getattr(chunk, "page_end", None)
        return payload

    return _build_payload


def build_image_payload_factory(
    request: ImagePayloadFactoryRequest,
) -> Callable[[Any], dict[str, object]]:
    """Build image-specific payloads with extracted image metadata."""

    def _build_payload(chunk: Any) -> dict[str, object]:
        """Build an image-chunk payload with URL, dimensions, and format."""
        return build_chunk_payload(
            ChunkPayloadRequest(
                chunk=chunk,
                doc_type="image",
                extra_fields={
                    "image_url": request.image_url,
                    "width": request.width,
                    "height": request.height,
                    "format": request.image_format,
                },
            )
        )

    return _build_payload


def build_video_payload_factory(
    request: VideoPayloadFactoryRequest,
) -> Callable[[Any], dict[str, object]]:
    """Build video-specific payloads with the source video location."""

    def _build_payload(chunk: Any) -> dict[str, object]:
        """Build a video-chunk payload with the source video URL."""
        return build_chunk_payload(
            ChunkPayloadRequest(
                chunk=chunk,
                doc_type="video",
                extra_fields={"video_url": request.video_url},
            )
        )

    return _build_payload
