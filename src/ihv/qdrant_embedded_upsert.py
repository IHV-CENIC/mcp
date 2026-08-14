"""Embed chunk batches and upsert their payloads through direct Qdrant transport."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct

from ihv import qdrant_transport as _transport_owner


@dataclass
class QdrantUpsertState:
    """Mutable state for multi-phase batched upserts into one collection.

    Attributes:
        collection_ready: Whether the destination collection has been created and, when
            applicable, cleared for the current document.
        vector_size: Embedding dimensionality discovered from the first emitted batch.
    """

    collection_ready: bool = False
    vector_size: int | None = None


@dataclass(frozen=True)
class QdrantEmbeddedUpsertRequest:
    """Configuration bundle for one embedded chunk upsert operation.

    Attributes:
        client: Qdrant client.
        collection: Destination collection name.
        chunks: Chunk records to embed and upsert.
        embedder: Embedder object exposing an ``embed`` method.
        batch_size: Number of chunks to embed per batch.
        build_payload: Callback that converts one chunk into a Qdrant payload.
        doc_id: Optional document ID whose existing points should be deleted before
            first upsert.
        state: Optional mutable upsert state reused across multi-phase indexing flows.
    """

    client: QdrantClient
    collection: str
    chunks: Sequence[Any]
    embedder: Any
    batch_size: int
    build_payload: Callable[[Any], dict[str, object]]
    doc_id: str | None
    state: QdrantUpsertState | None = None


def upsert_embedded_chunks(request: QdrantEmbeddedUpsertRequest) -> QdrantUpsertState:
    """Embed chunk text in batches and upsert the resulting points to Qdrant.

    Args:
        request: Typed Qdrant embedded-upsert configuration.

    Returns:
        Updated upsert state reflecting collection readiness and vector size.

    Raises:
        ValueError: If ``batch_size`` is not positive.
    """
    if request.batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    current_state = request.state or QdrantUpsertState()
    if not request.chunks:
        return current_state

    for offset in range(0, len(request.chunks), request.batch_size):
        batch_chunks = request.chunks[offset : offset + request.batch_size]
        batch_vectors = request.embedder.embed([chunk.text for chunk in batch_chunks])

        points: list[PointStruct] = []
        for chunk, vector_nd in zip(batch_chunks, batch_vectors, strict=True):
            vector = vector_nd.tolist()
            if current_state.vector_size is None:
                current_state.vector_size = len(vector)

            if not current_state.collection_ready:
                _transport_owner.ensure_collection(
                    request.client,
                    collection=request.collection,
                    vector_size=current_state.vector_size,
                )
                if request.doc_id is not None:
                    _transport_owner.delete_doc_points(
                        request.client,
                        collection=request.collection,
                        doc_id=request.doc_id,
                    )
                current_state.collection_ready = True

            points.append(
                PointStruct(
                    id=chunk.chunk_id,
                    vector=vector,
                    payload=request.build_payload(chunk),
                )
            )

        if points:
            request.client.upsert(
                collection_name=request.collection,
                points=points,
            )

    return current_state


__all__ = [
    "QdrantEmbeddedUpsertRequest",
    "QdrantUpsertState",
    "upsert_embedded_chunks",
]
