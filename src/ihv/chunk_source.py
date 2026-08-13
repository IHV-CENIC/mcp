"""Own normalized source identities and display metadata for indexed chunks.

Artifact chunkers prepare one :class:`ChunkDocumentContext` per source before delegating
record construction to :mod:`ihv.chunk_records`. Indexing entrypoints also use this owner for
stable source titles and UTC modification timestamps.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar


_UUID_NAMESPACE = uuid.UUID("7c8a3a5e-6f1d-4d87-a269-2d2c4c88a7d5")
SourceItemT = TypeVar("SourceItemT")


@dataclass(frozen=True)
class ChunkDocumentContext:
    """Represent the stable source identity shared by one document's chunks.

    Attributes:
        source_path: Stable normalized source identifier.
        doc_id: Stable document identifier derived from ``source_path``.
    """

    source_path: str
    doc_id: str


def chunk_id_for_document(doc_id: str, *, kind: str, chunk_index: int) -> str:
    """Derive a stable UUIDv5 chunk ID for one typed document position.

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
    """Normalize a source path and derive its stable document identifier.

    Args:
        source_path: Raw source path or URI-like identifier.

    Returns:
        Document context reused by every chunk built for the source.
    """

    normalized_source_path = _normalize_source_path(source_path)
    return ChunkDocumentContext(
        source_path=normalized_source_path,
        doc_id=_doc_id_for_source_path(normalized_source_path),
    )


def prepare_source_chunk_items(
    items: Iterable[SourceItemT],
    *,
    get_source_path: Callable[[SourceItemT], str],
    sort_key: Callable[[SourceItemT], Any] | None = None,
) -> tuple[list[SourceItemT], ChunkDocumentContext] | None:
    """Materialize source-backed items and prepare their shared document context.

    Args:
        items: Source-backed items that will become chunk records.
        get_source_path: Callback that extracts the shared source path from an item.
        sort_key: Optional key used to order the materialized items before chunking.

    Returns:
        The materialized items and shared source context, or ``None`` when no items exist.
    """

    items_list = list(items)
    if sort_key is not None:
        items_list.sort(key=sort_key)
    if not items_list:
        return None
    return items_list, prepare_chunk_document(get_source_path(items_list[0]))


def iso_utc_from_mtime(mtime_seconds: float) -> str:
    """Convert a UNIX modification timestamp to an ISO-8601 UTC string.

    Args:
        mtime_seconds: UNIX timestamp in seconds.

    Returns:
        ISO-8601 UTC timestamp string.
    """

    return datetime.fromtimestamp(mtime_seconds, tz=timezone.utc).isoformat()


def title_from_source_path(source_path: str) -> str:
    """Derive a display title from a source path basename.

    Args:
        source_path: Source path or URI-like identifier.

    Returns:
        Basename-style display title derived from the source path.
    """

    return Path(source_path).name


def _normalize_source_path(source_path: str) -> str:
    """Normalize a raw path into the stable identifier hashed by this owner.

    Args:
        source_path: Raw source path or URI-like identifier.

    Returns:
        Path using forward slashes and no leading ``./`` prefix.
    """

    normalized = source_path.replace("\\", "/").strip()
    if normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _doc_id_for_source_path(source_path: str) -> str:
    """Hash one already-normalized source path into its stable document ID.

    Args:
        source_path: Normalized source identifier.

    Returns:
        Stable UUIDv5 document identifier.
    """

    return str(uuid.uuid5(_UUID_NAMESPACE, f"doc:{source_path}"))


__all__ = [
    "ChunkDocumentContext",
    "chunk_id_for_document",
    "iso_utc_from_mtime",
    "prepare_chunk_document",
    "prepare_source_chunk_items",
    "title_from_source_path",
]
