"""Index extracted code symbols into Qdrant."""

from __future__ import annotations

from pathlib import Path

from ihv import indexing_results, indexing_upsert
from ihv.indexing_progress import IndexingRunContext
from ihv.artifact_chunking import chunk_code_symbols
from ihv.code_metadata import extract_code_metadata
from ihv.file_discovery import iter_files_by_extensions
from ihv.indexer_entrypoint_helpers import (
    IndexerRunSettings,
    TypedIndexerEntrypointRequest,
    run_typed_indexer_entrypoint,
)
from ihv.qdrant_payload_factories import build_code_payload_factory
from ihv.python_symbol_extraction import extract_python_symbols


def index_code_files(settings: IndexerRunSettings) -> dict[str, object]:
    """Index code files into Qdrant.

    Args:
        settings: Shared repository source, Qdrant target, and execution settings.

    Returns:
        Processed, skipped, and failed indexing counts.
    """

    def _index_code_path(
        context: IndexingRunContext,
        code_path: Path,
        source_path: str,
        mtime_iso: str,
    ) -> indexing_results.IndexingPathResult:
        """Extract Python symbols from one source file and upsert them into Qdrant.

        Args:
            context: Shared indexing runtime with the embedder and Qdrant client.
            code_path: Local source file being processed.
            source_path: Stable source identifier recorded in the payload.
            mtime_iso: Last-modified timestamp used for incremental state.

        Returns:
            Processed or skipped result for the source path.
        """
        meta = extract_code_metadata(code_path, repo_root=settings.root_dir)
        if meta.language != "python":
            return indexing_results.build_unprocessed_result(
                status="skipped",
                error=f"Unsupported language: {meta.language}",
            )

        symbols = extract_python_symbols(code_path, metadata=meta)
        chunks = chunk_code_symbols(
            symbols,
            last_modified=mtime_iso,
            chunk_id_kind="code",
        )
        return indexing_upsert.upsert_processed_chunk_result(
            indexing_upsert.ProcessedChunkUpsertRequest(
                context=context,
                collection=settings.collection,
                chunks=chunks,
                build_payload=build_code_payload_factory(),
            )
        )

    return run_typed_indexer_entrypoint(
        TypedIndexerEntrypointRequest(
            run=settings,
            default_extensions=[".py"],
            chunk_schema_version=3,
            discover_paths=iter_files_by_extensions,
            process_path=_index_code_path,
        )
    )


__all__ = ["index_code_files"]
