"""Shared helpers for discovery-driven indexer entrypoints."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from ihv import indexing_runtime
from ihv.file_discovery import iter_files_by_extensions


def resolve_file_extensions(
    extensions: list[str] | None,
    *,
    default_extensions: list[str],
) -> list[str]:
    """Return explicit extension overrides or a copy of the default set."""
    if extensions is None:
        return list(default_extensions)
    return list(extensions)


def run_discovered_indexer(
    *,
    root_dir: Path,
    extensions: list[str],
    state_path: Path,
    current_config: dict[str, Any],
    qdrant_url: str,
    collection: str,
    embedding_model: str,
    recreate_collection: bool,
    force_reindex: bool,
    max_files: int | None,
    discover_paths: Callable[..., Iterable[Path]] = iter_files_by_extensions,
    process_path: Callable[
        [indexing_runtime.IndexingRunContext, Path, str, str],
        indexing_runtime.IndexingPathResult,
    ],
) -> dict[str, object]:
    """Discover matching files and hand them off to the shared indexing runtime."""
    paths: Iterable[Path] = discover_paths(root_dir, extensions=extensions)
    return indexing_runtime.run_indexer(
        state_path=state_path,
        current_config=current_config,
        qdrant_url=qdrant_url,
        collection=collection,
        embedding_model=embedding_model,
        recreate_collection=recreate_collection,
        paths=paths,
        force_reindex=force_reindex,
        max_files=max_files,
        process_path=process_path,
    )


def run_indexer_entrypoint(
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
    build_current_config: Callable[[list[str]], dict[str, Any]],
    discover_paths: Callable[..., Iterable[Path]] = iter_files_by_extensions,
    process_path: Callable[
        [indexing_runtime.IndexingRunContext, Path, str, str],
        indexing_runtime.IndexingPathResult,
    ],
) -> dict[str, object]:
    """Resolve extensions, build config, and run one discovery-driven indexer wrapper."""
    file_extensions = resolve_file_extensions(
        extensions,
        default_extensions=default_extensions,
    )
    return run_discovered_indexer(
        root_dir=root_dir,
        extensions=file_extensions,
        state_path=state_path,
        current_config=build_current_config(file_extensions),
        qdrant_url=qdrant_url,
        collection=collection,
        embedding_model=embedding_model,
        recreate_collection=recreate_collection,
        force_reindex=force_reindex,
        max_files=max_files,
        discover_paths=discover_paths,
        process_path=process_path,
    )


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
    """Build the shared config callback and run one typed discovery-driven indexer.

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
        The standard indexing result payload from ``run_indexer_entrypoint``.
    """
    build_current_config = indexing_runtime.make_index_config_builder(
        chunk_schema_version=chunk_schema_version,
        embedding_model=embedding_model,
        extra_fields=extra_config_fields,
        include_extensions=include_extensions_in_config,
    )
    return run_indexer_entrypoint(
        root_dir=root_dir,
        extensions=extensions,
        default_extensions=default_extensions,
        state_path=state_path,
        qdrant_url=qdrant_url,
        collection=collection,
        embedding_model=embedding_model,
        recreate_collection=recreate_collection,
        force_reindex=force_reindex,
        max_files=max_files,
        build_current_config=build_current_config,
        discover_paths=discover_paths,
        process_path=process_path,
    )


__all__ = [
    "resolve_file_extensions",
    "run_discovered_indexer",
    "run_indexer_entrypoint",
    "run_typed_indexer_entrypoint",
]
