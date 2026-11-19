"""Create Qdrant clients and manage collection-level persistence operations."""

from __future__ import annotations

import os

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    VectorParams,
)

from common.config.environment import parse_int as _parse_int


def build_qdrant_client(
    *,
    qdrant_url: str,
    timeout: int | float | None = None,
) -> QdrantClient:
    """Create a Qdrant client using the shared environment-driven API key.

    Args:
        qdrant_url: Base URL for the target Qdrant deployment.
        timeout: Optional client timeout in seconds. When omitted,
            ``QDRANT_TIMEOUT_SECONDS`` may provide the shared runtime override.

    Returns:
        Configured Qdrant client.
    """
    api_key = os.environ.get("QDRANT_API_KEY")
    resolved_timeout = timeout
    raw_timeout = os.environ.get("QDRANT_TIMEOUT_SECONDS")
    if resolved_timeout is None and raw_timeout is not None:
        resolved_timeout = _parse_int(raw_timeout, default=0, allow_float=True)
    if resolved_timeout is None:
        return QdrantClient(url=qdrant_url, api_key=api_key)
    return QdrantClient(url=qdrant_url, api_key=api_key, timeout=int(resolved_timeout))


def recreate_collection_if_requested(
    client: QdrantClient,
    *,
    collection: str,
    recreate_collection: bool,
) -> None:
    """Best-effort collection reset used by indexing entrypoints.

    Args:
        client: Qdrant client.
        collection: Collection name to delete.
        recreate_collection: Whether deletion should be attempted.
    """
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
    """Ensure a Qdrant collection exists, creating it if missing.

    Args:
        client: Qdrant client.
        collection: Collection name to ensure.
        vector_size: Embedding dimensionality for the collection vectors.
        distance: Distance metric for the collection.
    """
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
    """Delete all points for a document from a collection.

    Args:
        client: Qdrant client.
        collection: Collection name to delete from.
        doc_id: Document identifier whose points should be removed.
    """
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


__all__ = [
    "build_qdrant_client",
    "delete_doc_points",
    "ensure_collection",
    "recreate_collection_if_requested",
]
