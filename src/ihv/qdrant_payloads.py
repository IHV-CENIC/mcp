"""Serialize normalized indexed chunks into shared Qdrant payloads.

This module owns the base payload defaults used by direct indexers and JSONL point generation.
It accepts dataclass chunk records emitted by runtime indexers and mapping records loaded from
chunk JSONL. Modality-specific metadata belongs to :mod:`ihv.qdrant_payload_factories`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any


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


__all__ = ["ChunkPayloadRequest", "build_chunk_payload"]
