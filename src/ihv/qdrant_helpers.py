"""Shared Qdrant helpers for retrieval and indexing code paths."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
import os
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)


@dataclass
class QdrantUpsertState:
    """Mutable state for multi-phase batched upserts into one collection."""

    collection_ready: bool = False
    vector_size: int | None = None


def build_chunk_payload(
    chunk: Any,
    *,
    doc_type: str,
    path: str | None = None,
    extra_fields: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build the shared base payload for one indexed chunk."""
    payload = asdict(chunk)
    payload.pop("chunk_id", None)
    payload.setdefault("doc_type", doc_type)
    payload.setdefault("path", path or payload.get("source_path", ""))
    if extra_fields:
        payload.update(extra_fields)
    return payload


def build_paper_payload_factory(
    *,
    level: str,
    target_tokens: int,
    parent_target_tokens: int | None = None,
    resolve_parent_chunk_id: Callable[[Any], str | None] | None = None,
) -> Callable[[Any], dict[str, object]]:
    """Build paper-specific payloads for parent or child chunks."""
    if level not in {"parent", "child"}:
        raise ValueError("level must be 'parent' or 'child'")

    chunk_target_tokens = (
        int(parent_target_tokens or 0) if level == "parent" else int(target_tokens)
    )

    def _build_payload(chunk: Any) -> dict[str, object]:
        """Build a paper-chunk payload with hierarchy level and parent-chunk linkage."""
        payload = build_chunk_payload(
            chunk,
            doc_type="paper",
            extra_fields={
                "chunk_level": level,
                "chunk_target_tokens": chunk_target_tokens,
            },
        )
        payload["parent_chunk_id"] = (
            getattr(chunk, "chunk_id", None)
            if level == "parent"
            else (
                resolve_parent_chunk_id(chunk) if resolve_parent_chunk_id is not None else None
            )
        )
        return payload

    return _build_payload


def build_code_payload_factory() -> Callable[[Any], dict[str, object]]:
    """Build code-specific payloads with module, symbol, and line metadata."""

    def _build_payload(chunk: Any) -> dict[str, object]:
        """Build a code-chunk payload with module name, symbol name, and line range."""
        payload = build_chunk_payload(
            chunk,
            doc_type="code",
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
    *,
    image_url: str,
    width: int,
    height: int,
    image_format: str | None,
) -> Callable[[Any], dict[str, object]]:
    """Build image-specific payloads with extracted image metadata."""

    def _build_payload(chunk: Any) -> dict[str, object]:
        """Build an image-chunk payload with URL, dimensions, and format."""
        return build_chunk_payload(
            chunk,
            doc_type="image",
            extra_fields={
                "image_url": image_url,
                "width": width,
                "height": height,
                "format": image_format,
            },
        )

    return _build_payload


def build_video_payload_factory(*, video_url: str) -> Callable[[Any], dict[str, object]]:
    """Build video-specific payloads with the source video location."""

    def _build_payload(chunk: Any) -> dict[str, object]:
        """Build a video-chunk payload with the source video URL."""
        return build_chunk_payload(
            chunk,
            doc_type="video",
            extra_fields={"video_url": video_url},
        )

    return _build_payload


def build_qdrant_client(
    *,
    qdrant_url: str,
    timeout: int | float | None = None,
) -> QdrantClient:
    """Create a Qdrant client using the shared env-driven API key."""
    api_key = os.environ.get("QDRANT_API_KEY")
    if timeout is None:
        return QdrantClient(url=qdrant_url, api_key=api_key)
    return QdrantClient(url=qdrant_url, api_key=api_key, timeout=int(timeout))


def recreate_collection_if_requested(
    client: QdrantClient,
    *,
    collection: str,
    recreate_collection: bool,
) -> None:
    """Best-effort collection reset used by indexing entrypoints."""
    if not recreate_collection:
        return
    try:
        client.delete_collection(collection_name=collection)
    except Exception:
        pass


def ensure_collection(
    client: QdrantClient,
    *,
    collection: str,
    vector_size: int,
    distance: Distance = Distance.COSINE,
) -> None:
    """Ensure a Qdrant collection exists, creating it if missing."""
    try:
        client.get_collection(collection)
        return
    except Exception:
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(
                size=vector_size,
                distance=distance,
            ),
        )


def delete_doc_points(
    client: QdrantClient,
    *,
    collection: str,
    doc_id: str,
) -> None:
    """Delete all points for a document from a collection."""
    client.delete(
        collection_name=collection,
        points_selector=Filter(
            must=[
                FieldCondition(
                    key="doc_id",
                    match=MatchValue(value=doc_id),
                )
            ]
        ),
    )


def upsert_embedded_chunks(
    *,
    client: QdrantClient,
    collection: str,
    chunks: Sequence[Any],
    embedder: Any,
    batch_size: int,
    build_payload: Callable[[Any], dict[str, object]],
    doc_id: str | None,
    state: QdrantUpsertState | None = None,
) -> QdrantUpsertState:
    """Embed chunk text in batches and upsert the resulting points to Qdrant."""
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    current_state = state or QdrantUpsertState()
    if not chunks:
        return current_state

    for offset in range(0, len(chunks), batch_size):
        batch_chunks = chunks[offset : offset + batch_size]
        batch_vectors = embedder.embed([chunk.text for chunk in batch_chunks])

        points: list[PointStruct] = []
        for chunk, vector_nd in zip(batch_chunks, batch_vectors, strict=True):
            vector = vector_nd.tolist()
            if current_state.vector_size is None:
                current_state.vector_size = len(vector)

            if not current_state.collection_ready:
                ensure_collection(
                    client,
                    collection=collection,
                    vector_size=current_state.vector_size,
                )
                if doc_id is not None:
                    delete_doc_points(
                        client,
                        collection=collection,
                        doc_id=doc_id,
                    )
                current_state.collection_ready = True

            points.append(
                PointStruct(
                    id=chunk.chunk_id,
                    vector=vector,
                    payload=build_payload(chunk),
                )
            )

        if points:
            client.upsert(
                collection_name=collection,
                points=points,
            )

    return current_state
