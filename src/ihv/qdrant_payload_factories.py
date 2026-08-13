"""Build modality-specific Qdrant payload factories for direct indexers.

Paper, code, image, and video indexers use this module to add their retrieval metadata to the
shared chunk serialization contract from :mod:`ihv.qdrant_payloads`. JSONL point generation
imports that base owner directly and does not depend on modality policy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from ihv.qdrant_payloads import ChunkPayloadRequest as _ChunkPayloadRequest
from ihv.qdrant_payloads import build_chunk_payload as _build_chunk_payload


@dataclass(frozen=True)
class PaperPayloadFactoryRequest:
    """Configure paper chunk payload builders.

    Attributes:
        level: Hierarchy level, either ``"parent"`` or ``"child"``.
        target_tokens: Child-chunk token target.
        parent_target_tokens: Optional parent-chunk token target.
        resolve_parent_chunk_id: Optional callback that resolves a parent chunk ID for
            children.
    """

    level: Literal["parent", "child"]
    target_tokens: int
    parent_target_tokens: int | None = None
    resolve_parent_chunk_id: Callable[[Any], str | None] | None = None


@dataclass(frozen=True)
class ImagePayloadFactoryRequest:
    """Configure image chunk payload builders.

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
    """Configure video chunk payload builders.

    Attributes:
        video_url: Retrievable URL for the source video.
    """

    video_url: str


def build_paper_payload_factory(
    request: PaperPayloadFactoryRequest,
) -> Callable[[Any], dict[str, object]]:
    """Build paper-specific payloads for parent or child chunks.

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
        """Build one paper payload with hierarchy and parent linkage.

        Args:
            chunk: Paper chunk record accepted by the shared payload owner.

        Returns:
            Qdrant payload with paper hierarchy metadata.
        """
        payload = _build_chunk_payload(
            _ChunkPayloadRequest(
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
    """Build code-specific payloads with module, symbol, and line metadata.

    Returns:
        Payload builder for indexed code-symbol chunks.
    """

    def _build_payload(chunk: Any) -> dict[str, object]:
        """Build one code payload with symbol location metadata.

        Args:
            chunk: Code chunk record accepted by the shared payload owner.

        Returns:
            Qdrant payload with module, symbol, and source-line fields.
        """
        payload = _build_chunk_payload(
            _ChunkPayloadRequest(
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
    """Build image-specific payloads with extracted image metadata.

    Args:
        request: Image URL, dimensions, and format applied to every chunk.

    Returns:
        Payload builder for indexed image-text chunks.
    """

    def _build_payload(chunk: Any) -> dict[str, object]:
        """Build one image payload with source-image metadata.

        Args:
            chunk: Image-text chunk accepted by the shared payload owner.

        Returns:
            Qdrant payload with URL, dimensions, and image format.
        """
        return _build_chunk_payload(
            _ChunkPayloadRequest(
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
    """Build video-specific payloads with the source video location.

    Args:
        request: Source-video URL applied to every chunk.

    Returns:
        Payload builder for indexed video-text chunks.
    """

    def _build_payload(chunk: Any) -> dict[str, object]:
        """Build one video payload with its source URL.

        Args:
            chunk: Video-text chunk accepted by the shared payload owner.

        Returns:
            Qdrant payload with the source video URL.
        """
        return _build_chunk_payload(
            _ChunkPayloadRequest(
                chunk=chunk,
                doc_type="video",
                extra_fields={"video_url": request.video_url},
            )
        )

    return _build_payload


__all__ = [
    "ImagePayloadFactoryRequest",
    "PaperPayloadFactoryRequest",
    "VideoPayloadFactoryRequest",
    "build_code_payload_factory",
    "build_image_payload_factory",
    "build_paper_payload_factory",
    "build_video_payload_factory",
]
