"""Shared helpers for discovery-driven indexer entrypoints."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ihv import indexing_runtime
from ihv.file_discovery import iter_files_by_extensions
from ihv.indexing_state import make_index_config_builder

PathDiscoverer = Callable[..., Iterable[Path]]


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
class TypedIndexerEntrypointRequest:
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
    process_path: indexing_runtime.IndexingPathProcessor
    extra_config_fields: Mapping[str, object] | None = None
    include_extensions_in_config: bool = True
    discover_paths: PathDiscoverer = iter_files_by_extensions


def run_typed_indexer_entrypoint(
    request: TypedIndexerEntrypointRequest,
) -> dict[str, object]:
    """Discover matching files and run one typed discovery-driven indexer.

    This helper centralizes the common entrypoint flow used by the typed image, video, code,
    and paper indexers: resolve the effective extension list, build the persisted runtime
    configuration, discover candidate source paths, and then hand the resulting sequence to the
    shared indexing loop.

    Args:
        request: Typed request object describing discovery, config, and per-path processing.

    Returns:
        The standard indexing result payload from :func:`ihv.indexing_runtime.run_indexer`,
        including processed/skipped/failed counts and collection/state metadata.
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
    paths: Iterable[Path] = request.discover_paths(
        request.run.root_dir,
        extensions=file_extensions,
    )
    return indexing_runtime.run_indexer(
        indexing_runtime.IndexingRunRequest(
            state_path=request.run.state_path,
            current_config=build_current_config(file_extensions),
            qdrant_url=request.run.qdrant_url,
            collection=request.run.collection,
            embedding_model=request.run.embedding_model,
            recreate_collection=request.run.recreate_collection,
            paths=paths,
            force_reindex=request.run.force_reindex,
            max_files=request.run.max_files,
            process_path=request.process_path,
        )
    )


__all__ = [
    "IndexerRunSettings",
    "TypedIndexerEntrypointRequest",
    "run_typed_indexer_entrypoint",
]
