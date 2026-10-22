"""Set up shared indexer context and orchestrate per-file processing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from ihv.embedding_config import load_embedding_runtime_config
from ihv.embeddings import create_text_embedder
from ihv.indexing_results import IndexingPathResult, build_unprocessed_result
from ihv.indexing_progress import IndexingRunContext as _IndexingRunContext
from ihv.indexing_state import load_state, save_state
from ihv import qdrant_transport
from common.time_helpers import format_file_mtime_utc as _format_file_mtime_utc


IndexingPathProcessor = Callable[
    [_IndexingRunContext, Path, str, str],
    IndexingPathResult,
]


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


def _build_indexing_context(request: IndexingRunRequest) -> _IndexingRunContext:
    """Load progress and initialize embedding and Qdrant clients for one request.

    Args:
        request: Full run settings used to initialize the shared context.

    Returns:
        Mutable progress and clients shared by all paths in this run.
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

    return _IndexingRunContext(
        state_path=request.state_path,
        state=state,
        docs=docs,
        config_changed=config_changed,
        embedder=embedder,
        embedding_batch_size=embedding_config.batch_size,
        client=client,
    )


def _run_indexing_loop(
    request: IndexingRunRequest, context: _IndexingRunContext
) -> dict[str, int]:
    """Run the shared per-file indexing loop for one indexer invocation.

    Args:
        request: Full run settings and path processor.
        context: Mutable progress and clients for this run.

    Returns:
        Processed, skipped, and failed path counts for the run.

    Raises:
        ValueError: If the status is unknown or a failed result has an error value of None.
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

        if context.should_skip(
            source_path=source_path,
            mtime_iso=mtime_iso,
            force_reindex=request.force_reindex,
        ):
            counts["skipped"] += 1
            continue

        try:
            result = request.process_path(context, path, source_path, mtime_iso)
        except Exception as exc:
            result = build_unprocessed_result(
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )

        context.record_result(
            source_path=source_path,
            mtime_iso=mtime_iso,
            result=result,
        )
        if result.status not in counts:
            raise ValueError(f"unknown indexing status: {result.status}")
        counts[result.status] += 1

    save_state(context.state_path, context.state)
    return counts


def run_indexer(request: IndexingRunRequest) -> dict[str, object]:
    """Run setup, per-path processing, and incremental checkpoints from one request.

    Processor exceptions become failed results. Setup, source-stat, and checkpoint
    errors propagate. Save each valid result before counting it, then save the final state.

    Args:
        request: Typed runtime request describing setup, discovery, and per-path processing.

    Returns:
        Summary counts plus the persisted state path and target collection name.

    Raises:
        ValueError: If a failed result has an error value of None or an unknown status.
    """
    context = _build_indexing_context(request)
    counts = _run_indexing_loop(request, context)
    return {
        **counts,
        "state_path": str(request.state_path),
        "collection": request.collection,
    }
