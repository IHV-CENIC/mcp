"""Discover artifacts, configure shared indexing, and checkpoint per-file results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Callable, Iterable, Mapping, Sequence

from ihv.embedding_config import load_embedding_runtime_config
from ihv.embeddings import create_text_embedder
from ihv.indexing_results import IndexingPathResult, build_unprocessed_result
from ihv.indexing_progress import IndexingRunContext as _IndexingRunContext
from ihv.indexing_state import load_state, save_state, make_index_config_builder
from ihv.file_discovery import iter_files_by_extensions

from ihv import qdrant_transport
from common.values.time_helpers import format_file_mtime_utc as _format_file_mtime_utc


PathDiscoverer = Callable[..., Iterable[Path]]
IndexingPathProcessor = Callable[
    [_IndexingRunContext, Path, str, str],
    IndexingPathResult,
]


@dataclass(frozen=True)
class IndexerRunSettings:
    """Define source, target, and execution policy shared by typed indexers.

    Args:
        root_dir: Directory that will be searched for indexable artifacts.
        state_path: Path to the persisted indexer state file.
        qdrant_url: Qdrant base URL.
        collection: Target Qdrant collection name.
        embedding_model: Embedding model identifier for the run.
        extensions: Optional explicit extension override list.
        max_files: Optional maximum number of discovered files to process.
        force_reindex: Whether unchanged artifacts should be processed again.
        recreate_collection: Whether to recreate the target collection before indexing.
    """

    root_dir: Path
    state_path: Path
    qdrant_url: str
    collection: str
    embedding_model: str
    extensions: Sequence[str] | None = None
    max_files: int | None = None
    force_reindex: bool = False
    recreate_collection: bool = False


@dataclass(frozen=True)
class IndexingRunRequest:
    """Add artifact-specific discovery and processing policy to shared run settings.

    Args:
        run: Source, target, and execution settings shared by every typed indexer.
        default_extensions: Default extension list when the run has no override.
        chunk_schema_version: Schema version recorded in the persisted index config.
        process_path: Per-path indexing implementation for the typed entrypoint.
        extra_config_fields: Additional config fields to persist for the typed entrypoint.
        include_extensions_in_config: Whether resolved file extensions belong in config.
        discover_paths: Discovery helper used to enumerate source files.
    """

    run: IndexerRunSettings
    default_extensions: Sequence[str]
    chunk_schema_version: int
    process_path: IndexingPathProcessor
    extra_config_fields: Mapping[str, object] | None = None
    include_extensions_in_config: bool = True
    discover_paths: PathDiscoverer = iter_files_by_extensions


def _build_indexing_context(
    request: IndexingRunRequest, current_config: dict[str, Any]
) -> _IndexingRunContext:
    """Load progress and initialize embedding and Qdrant clients for one request.

    Args:
        request: Full run settings used to initialize the shared context.
        current_config: Resolved artifact configuration for change detection.

    Returns:
        Mutable progress and clients shared by all paths in this run.
    """
    state = load_state(request.run.state_path)
    docs = state.get("docs")
    if not isinstance(docs, dict):
        docs = {}
        state["docs"] = docs

    previous_config = state.get("index_config")
    config_changed = previous_config != current_config
    if config_changed:
        state["index_config"] = current_config
        save_state(request.run.state_path, state)

    embedding_config = load_embedding_runtime_config()
    embedder = create_text_embedder(
        model_name=request.run.embedding_model,
        runtime_config=embedding_config,
        retry_invalid_protobuf=True,
    )
    client = qdrant_transport.build_qdrant_client(qdrant_url=request.run.qdrant_url)
    qdrant_transport.recreate_collection_if_requested(
        client,
        collection=request.run.collection,
        recreate_collection=request.run.recreate_collection,
    )

    return _IndexingRunContext(
        state_path=request.run.state_path,
        state=state,
        docs=docs,
        config_changed=config_changed,
        embedder=embedder,
        embedding_batch_size=embedding_config.batch_size,
        client=client,
    )


def _run_indexing_loop(
    request: IndexingRunRequest, context: _IndexingRunContext, paths: Iterable[Path]
) -> dict[str, int]:
    """Run the shared per-file indexing loop for one indexer invocation.

    Args:
        request: Full run settings and path processor.
        context: Mutable progress and clients for this run.
        paths: Discovered source paths in their original iteration order.

    Returns:
        Processed, skipped, and failed path counts for the run.

    Raises:
        ValueError: If the status is unknown or a failed result has an error value of None.
    """
    counts = {"processed": 0, "skipped": 0, "failed": 0}

    for path in paths:
        if (
            request.run.max_files is not None
            and counts["processed"] + counts["skipped"] >= request.run.max_files
        ):
            break

        source_path = path.as_posix()
        mtime_iso = _format_file_mtime_utc(path.stat().st_mtime)

        if context.should_skip(
            source_path=source_path,
            mtime_iso=mtime_iso,
            force_reindex=request.run.force_reindex,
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
    file_extensions = (
        list(request.run.extensions)
        if request.run.extensions is not None
        else list(request.default_extensions)
    )
    build_current_config = make_index_config_builder(
        chunk_schema_version=request.chunk_schema_version,
        embedding_model=request.run.embedding_model,
        extra_fields=(
            dict(request.extra_config_fields) if request.extra_config_fields else None
        ),
        include_extensions=request.include_extensions_in_config,
    )
    paths = request.discover_paths(request.run.root_dir, extensions=file_extensions)
    context = _build_indexing_context(request, build_current_config(file_extensions))
    counts = _run_indexing_loop(request, context, paths)
    return {
        **counts,
        "state_path": str(request.run.state_path),
        "collection": request.run.collection,
    }
