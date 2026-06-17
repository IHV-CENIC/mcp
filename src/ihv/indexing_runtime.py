"""Shared runtime helpers for retrieval indexers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from ihv.chunk_utils import iso_utc_from_mtime
from ihv.embeddings import create_text_embedder, load_embedding_runtime_config
from ihv.indexing_state import load_state, save_state
from ihv import qdrant_helpers


@dataclass
class IndexingRunContext:
    """Shared runtime state for a single indexer invocation.

    Attributes:
        state_path: Path to the persisted indexer state file.
        state: Loaded mutable state dictionary for the current run.
        docs: Convenience reference to `state["docs"]`.
        config_changed: Whether the current index config differs from persisted state.
        embedder: Text embedding runtime used for upsert operations.
        embedding_batch_size: Batch size forwarded to the embedding runtime.
        client: Qdrant client configured for the current indexing run.
    """

    state_path: Path
    state: dict[str, Any]
    docs: dict[str, Any]
    config_changed: bool
    embedder: Any
    embedding_batch_size: int
    client: Any


@dataclass(frozen=True)
class IndexingPathResult:
    """Result of indexing one discovered source path.

    Attributes:
        status: Final disposition for the source path.
        doc_id: Persisted document identifier when one was produced.
        chunks: Number of chunks generated for the source path.
        error: Optional failure or skip reason stored in state.
        extra_fields: Additional state fields persisted alongside the standard result.
    """

    status: Literal["processed", "skipped", "failed"]
    doc_id: str | None
    chunks: int
    error: str | None = None
    extra_fields: dict[str, object] | None = None


IndexingPathProcessor = Callable[
    [IndexingRunContext, Path, str, str],
    IndexingPathResult,
]
IndexingLoopPathProcessor = Callable[[Path, str, str], IndexingPathResult]


@dataclass(frozen=True)
class IndexingContextRequest:
    """Configuration bundle for shared indexing context setup.

    Attributes:
        state_path: JSON state file used to persist indexing progress.
        current_config: Current config snapshot for change detection.
        qdrant_url: Base URL for the target Qdrant instance.
        collection: Qdrant collection used for upsert operations.
        embedding_model: Embedding model identifier for text encoding.
        recreate_collection: Whether to recreate the Qdrant collection before indexing.
    """

    state_path: Path
    current_config: dict[str, Any]
    qdrant_url: str
    collection: str
    embedding_model: str
    recreate_collection: bool


@dataclass(frozen=True)
class IndexingRunRequest:
    """Configuration bundle for one full shared indexing runtime invocation.

    Attributes:
        state_path: JSON state file used to persist indexing progress.
        current_config: Current config snapshot for change detection.
        qdrant_url: Base URL for the target Qdrant instance.
        collection: Qdrant collection used for upsert operations.
        embedding_model: Embedding model identifier for text encoding.
        recreate_collection: Whether to recreate the Qdrant collection before indexing.
        paths: Source paths discovered for the current run.
        force_reindex: Whether unchanged files should still be reprocessed.
        max_files: Optional limit on processed plus skipped paths.
        process_path: Callback that indexes one path using the prepared run context.
    """

    state_path: Path
    current_config: dict[str, Any]
    qdrant_url: str
    collection: str
    embedding_model: str
    recreate_collection: bool
    paths: Iterable[Path]
    force_reindex: bool
    max_files: int | None
    process_path: IndexingPathProcessor


@dataclass(frozen=True)
class IndexingLoopRequest:
    """Configuration bundle for one shared per-file indexing loop.

    Attributes:
        context: Shared indexing runtime context.
        paths: Source paths discovered for the current run.
        force_reindex: Whether unchanged files should still be reprocessed.
        max_files: Optional limit on processed plus skipped paths.
        process_path: Per-path callback that performs extraction and indexing.
    """

    context: IndexingRunContext
    paths: Iterable[Path]
    force_reindex: bool
    max_files: int | None
    process_path: IndexingLoopPathProcessor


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
    upsert_state: qdrant_helpers.QdrantUpsertState | None = None


def build_processed_result(
    *,
    chunks: Sequence[Any],
    doc_id: str | None = None,
    extra_fields: dict[str, object] | None = None,
) -> IndexingPathResult:
    """Convert indexed chunks into the standard processed-path result.

    Args:
        chunks: Generated chunk objects for one source path.
        doc_id: Optional explicit document identifier.
        extra_fields: Optional extra fields persisted to the state file.

    Returns:
        A processed result that derives `doc_id` from the first chunk when needed.
    """
    resolved_doc_id = doc_id
    if resolved_doc_id is None and chunks:
        resolved_doc_id = getattr(chunks[0], "doc_id", None)

    return IndexingPathResult(
        status="processed",
        doc_id=resolved_doc_id,
        chunks=len(chunks),
        extra_fields=extra_fields,
    )


def build_skipped_result(
    *,
    error: str,
    doc_id: str | None = None,
    extra_fields: dict[str, object] | None = None,
) -> IndexingPathResult:
    """Build the standard skipped-path result for extraction or discovery short-circuits.

    Args:
        error: Human-readable reason the path was skipped.
        doc_id: Optional existing document identifier for the skipped path.
        extra_fields: Optional extra fields persisted to the state file.

    Returns:
        A standardized skipped result with zero generated chunks.
    """
    return IndexingPathResult(
        status="skipped",
        doc_id=doc_id,
        chunks=0,
        error=error,
        extra_fields=extra_fields,
    )


def upsert_processed_chunks(
    request: ProcessedChunkUpsertRequest,
) -> tuple[IndexingPathResult, qdrant_helpers.QdrantUpsertState | None]:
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

    next_state = qdrant_helpers.upsert_embedded_chunks(
        qdrant_helpers.QdrantEmbeddedUpsertRequest(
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


def build_indexing_context(request: IndexingContextRequest) -> IndexingRunContext:
    """Prepare shared state, embedder, and Qdrant client for an indexer run.

    Args:
        request: Typed indexing context setup configuration.

    Returns:
        The fully prepared indexing runtime context for the run.
    """
    state = load_state(request.state_path)
    docs = state.get("docs")
    if not isinstance(docs, dict):
        docs = {}
        state["docs"] = docs

    previous_config = state.get("index_config")
    config_changed = previous_config != request.current_config
    if config_changed:
        state["index_config"] = request.current_config
        save_state(request.state_path, state)

    embedding_config = load_embedding_runtime_config()
    embedder = create_text_embedder(
        model_name=request.embedding_model,
        runtime_config=embedding_config,
        retry_invalid_protobuf=True,
    )
    client = qdrant_helpers.build_qdrant_client(qdrant_url=request.qdrant_url)
    qdrant_helpers.recreate_collection_if_requested(
        client,
        collection=request.collection,
        recreate_collection=request.recreate_collection,
    )

    return IndexingRunContext(
        state_path=request.state_path,
        state=state,
        docs=docs,
        config_changed=config_changed,
        embedder=embedder,
        embedding_batch_size=embedding_config.batch_size,
        client=client,
    )


def should_skip_indexing_path(
    context: IndexingRunContext,
    *,
    source_path: str,
    mtime_iso: str,
    force_reindex: bool,
) -> bool:
    """Return whether an unchanged source can be skipped for this run.

    Args:
        context: Shared indexing runtime context.
        source_path: Source path being considered for indexing.
        mtime_iso: Current source modification time in normalized UTC form.
        force_reindex: Whether the caller requested a full reindex regardless of state.

    Returns:
        `True` when persisted state shows the source is unchanged and error-free.
    """
    previous = context.docs.get(source_path)
    return (
        not force_reindex
        and not context.config_changed
        and isinstance(previous, dict)
        and previous.get("mtime") == mtime_iso
        and not previous.get("error")
    )


def persist_doc_state(
    context: IndexingRunContext,
    *,
    source_path: str,
    mtime_iso: str,
    doc_id: str | None,
    chunks: int,
    error: str | None = None,
    extra_fields: dict[str, object] | None = None,
) -> None:
    """Write one document's state entry and persist the state file.

    Args:
        context: Shared indexing runtime context.
        source_path: Source path being recorded.
        mtime_iso: Current source modification time in normalized UTC form.
        doc_id: Persisted document identifier, if one exists.
        chunks: Number of generated chunks for the source path.
        error: Optional failure or skip reason.
        extra_fields: Optional extra state fields for this document.
    """
    doc_state: dict[str, object] = {
        "mtime": mtime_iso,
        "doc_id": doc_id,
        "chunks": chunks,
    }
    if extra_fields:
        doc_state.update(extra_fields)
    if error is not None:
        doc_state["error"] = error

    context.docs[source_path] = doc_state
    save_state(context.state_path, context.state)


def run_indexing_loop(request: IndexingLoopRequest) -> dict[str, int]:
    """Run the shared per-file indexing loop for one indexer invocation.

    Args:
        request: Typed per-file indexing loop configuration.

    Returns:
        Processed, skipped, and failed path counts for the run.
    """
    processed = 0
    skipped = 0
    failed = 0

    for path in request.paths:
        if request.max_files is not None and processed + skipped >= request.max_files:
            break

        source_path = path.as_posix()
        mtime_iso = iso_utc_from_mtime(path.stat().st_mtime)

        if should_skip_indexing_path(
            request.context,
            source_path=source_path,
            mtime_iso=mtime_iso,
            force_reindex=request.force_reindex,
        ):
            skipped += 1
            continue

        try:
            result = request.process_path(path, source_path, mtime_iso)
        except Exception as exc:
            persist_doc_state(
                request.context,
                source_path=source_path,
                mtime_iso=mtime_iso,
                doc_id=None,
                chunks=0,
                error=f"{type(exc).__name__}: {exc}",
            )
            failed += 1
            continue

        if result.status == "failed" and result.error is None:
            raise ValueError("failed indexing results require an error message")

        persist_doc_state(
            request.context,
            source_path=source_path,
            mtime_iso=mtime_iso,
            doc_id=result.doc_id,
            chunks=result.chunks,
            error=result.error,
            extra_fields=result.extra_fields,
        )

        if result.status == "processed":
            processed += 1
        elif result.status == "skipped":
            skipped += 1
        elif result.status == "failed":
            failed += 1
        else:
            raise ValueError(f"unknown indexing status: {result.status}")

    save_state(request.context.state_path, request.context.state)
    return {
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
    }


def run_indexer(request: IndexingRunRequest) -> dict[str, object]:
    """Run a full indexing entrypoint using the shared setup and loop helpers.

    Args:
        request: Typed runtime request describing setup, discovery, and per-path processing.

    Returns:
        Summary counts plus the persisted state path and target collection name.
    """
    context = build_indexing_context(
        IndexingContextRequest(
            state_path=request.state_path,
            current_config=request.current_config,
            qdrant_url=request.qdrant_url,
            collection=request.collection,
            embedding_model=request.embedding_model,
            recreate_collection=request.recreate_collection,
        )
    )

    counts = run_indexing_loop(
        IndexingLoopRequest(
            context=context,
            paths=request.paths,
            force_reindex=request.force_reindex,
            max_files=request.max_files,
            process_path=lambda path, source_path, mtime_iso: request.process_path(
                context,
                path,
                source_path,
                mtime_iso,
            ),
        ),
    )
    return {
        **counts,
        "state_path": str(request.state_path),
        "collection": request.collection,
    }
