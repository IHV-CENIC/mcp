"""Shared helpers for discovery-driven indexer entrypoints."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from ihv import indexing_runtime
from ihv.file_discovery import iter_files_by_extensions
from ihv.indexing_state import make_index_config_builder


def run_typed_indexer_entrypoint(
    *,
    root_dir: Path,
    extensions: list[str] | None,
    default_extensions: list[str],
    state_path: Path,
    qdrant_url: str,
    collection: str,
    embedding_model: str,
    recreate_collection: bool,
    force_reindex: bool,
    max_files: int | None,
    chunk_schema_version: int,
    extra_config_fields: dict[str, object] | None = None,
    include_extensions_in_config: bool = True,
    discover_paths: Callable[..., Iterable[Path]] = iter_files_by_extensions,
    process_path: Callable[
        [indexing_runtime.IndexingRunContext, Path, str, str],
        indexing_runtime.IndexingPathResult,
    ],
) -> dict[str, object]:
    """Discover matching files and run one typed discovery-driven indexer.

    This helper centralizes the common entrypoint flow used by the typed image, video, code,
    and paper indexers: resolve the effective extension list, build the persisted runtime
    configuration, discover candidate source paths, and then hand the resulting sequence to the
    shared indexing loop.

    Args:
        root_dir: Directory that will be searched for indexable artifacts.
        extensions: Optional explicit extension override list.
        default_extensions: Default extension list when no override is supplied.
        state_path: Path to the persisted indexer state file.
        qdrant_url: Qdrant base URL.
        collection: Target Qdrant collection name.
        embedding_model: Embedding model identifier for the run.
        recreate_collection: Whether to recreate the collection before indexing.
        force_reindex: Whether to skip unchanged-file checks.
        max_files: Optional limit on the number of discovered files to process.
        chunk_schema_version: Schema version recorded in the persisted index config.
        extra_config_fields: Additional config fields to persist for the typed entrypoint.
        include_extensions_in_config: Whether resolved file extensions belong in config.
        discover_paths: Discovery helper used to enumerate source files.
        process_path: Per-path indexing implementation for the typed entrypoint.

    Returns:
        The standard indexing result payload from :func:`ihv.indexing_runtime.run_indexer`,
        including processed/skipped/failed counts and collection/state metadata.
    """
    file_extensions = list(extensions) if extensions is not None else list(default_extensions)
    build_current_config = make_index_config_builder(
        chunk_schema_version=chunk_schema_version,
        embedding_model=embedding_model,
        extra_fields=extra_config_fields,
        include_extensions=include_extensions_in_config,
    )
    paths: Iterable[Path] = discover_paths(root_dir, extensions=file_extensions)
    return indexing_runtime.run_indexer(
        state_path=state_path,
        current_config=build_current_config(file_extensions),
        qdrant_url=qdrant_url,
        collection=collection,
        embedding_model=embedding_model,
        recreate_collection=recreate_collection,
        paths=paths,
        force_reindex=force_reindex,
        max_files=max_files,
        process_path=process_path,
    )


__all__ = [
    "run_typed_indexer_entrypoint",
]
