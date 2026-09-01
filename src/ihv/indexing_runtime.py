"""Set up shared indexer context and orchestrate per-file processing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from ihv.embedding_config import load_embedding_runtime_config
from ihv.embeddings import create_text_embedder
from ihv.indexing_results import IndexingPathResult, build_unprocessed_result
from ihv.indexing_progress import (
    IndexingRunContext,
    increment_indexing_count,
    persist_indexing_result,
    should_skip_indexing_path,
)
from ihv.indexing_state import load_state, save_state
from ihv import qdrant_transport
from scripts.time_helpers import format_file_mtime_utc as _format_file_mtime_utc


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
    client = qdrant_transport.build_qdrant_client(qdrant_url=request.qdrant_url)
    qdrant_transport.recreate_collection_if_requested(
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


def run_indexing_loop(request: IndexingLoopRequest) -> dict[str, int]:
    """Run the shared per-file indexing loop for one indexer invocation.

    Args:
        request: Typed per-file indexing loop configuration.

    Returns:
        Processed, skipped, and failed path counts for the run.
    """
    counts = {"processed": 0, "skipped": 0, "failed": 0}

    for path in request.paths:
        if (
            request.max_files is not None
            and counts["processed"] + counts["skipped"] >= request.max_files
        ):
            break

        source_path = path.as_posix()
        mtime_iso = _format_file_mtime_utc(path.stat().st_mtime)

        if should_skip_indexing_path(
            request.context,
            source_path=source_path,
            mtime_iso=mtime_iso,
            force_reindex=request.force_reindex,
        ):
            counts["skipped"] += 1
            continue

        try:
            result = request.process_path(path, source_path, mtime_iso)
        except Exception as exc:
            result = build_unprocessed_result(
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )

        persist_indexing_result(
            request.context,
            source_path=source_path,
            mtime_iso=mtime_iso,
            result=result,
        )
        increment_indexing_count(counts, result.status)

    save_state(request.context.state_path, request.context.state)
    return counts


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
