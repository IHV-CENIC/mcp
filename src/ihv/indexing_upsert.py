"""Shared processed-chunk upsert helpers for retrieval indexers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ihv import qdrant_embedded_upsert
from ihv.indexing_results import (
    IndexingPathResult,
    build_processed_result,
)
from ihv.indexing_progress import IndexingRunContext


@dataclass(frozen=True)
class ProcessedChunkUpsertRequest:
    """Configuration bundle for one processed chunk upsert operation.

    Attributes:
        context: Shared indexing runtime context.
        collection: Qdrant collection to receive the chunks.
        chunks: Generated chunks for the current source path.
        build_payload: Callback that converts a chunk into a Qdrant payload.
        doc_id: Optional explicit document identifier for the result.
        extra_fields: Optional extra fields persisted to the state file.
        upsert_state: Existing batched upsert state reused across files.
    """

    context: IndexingRunContext
    collection: str
    chunks: Sequence[Any]
    build_payload: Callable[[Any], dict[str, object]]
    doc_id: str | None = None
    extra_fields: dict[str, object] | None = None
    upsert_state: qdrant_embedded_upsert.QdrantUpsertState | None = None


def upsert_processed_chunks(
    request: ProcessedChunkUpsertRequest,
) -> tuple[IndexingPathResult, qdrant_embedded_upsert.QdrantUpsertState | None]:
    """Build one processed result and upsert the chunk set when it is non-empty.

    Args:
        request: Typed processed-chunk upsert configuration for one source path.

    Returns:
        The processed-path result plus the updated Qdrant upsert state.
    """
    result = build_processed_result(
        chunks=request.chunks,
        doc_id=request.doc_id,
        extra_fields=request.extra_fields,
    )
    if not request.chunks or result.doc_id is None:
        return result, request.upsert_state

    next_state = qdrant_embedded_upsert.upsert_embedded_chunks(
        qdrant_embedded_upsert.QdrantEmbeddedUpsertRequest(
            client=request.context.client,
            collection=request.collection,
            chunks=request.chunks,
            embedder=request.context.embedder,
            batch_size=request.context.embedding_batch_size,
            build_payload=request.build_payload,
            doc_id=result.doc_id,
            state=request.upsert_state,
        )
    )
    return result, next_state


def upsert_processed_chunk_result(
    request: ProcessedChunkUpsertRequest,
) -> IndexingPathResult:
    """Upsert processed chunks when the caller does not need the updated batch state.

    Args:
        request: Typed processed-chunk upsert configuration for one source path.

    Returns:
        The standard processed-path result from the shared chunk upsert helper.
    """
    result, _ = upsert_processed_chunks(request)
    return result


__all__ = [
    "ProcessedChunkUpsertRequest",
    "upsert_processed_chunk_result",
    "upsert_processed_chunks",
]
