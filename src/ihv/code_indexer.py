"""Index extracted code symbols into Qdrant."""

from __future__ import annotations

from pathlib import Path

from ihv import indexing_results, indexing_runtime, indexing_upsert
from ihv.artifact_chunking import chunk_code_symbols
from ihv.chunk_models import CodeSymbolRecord
from ihv.code_extract import extract_code_metadata, extract_python_symbols
from ihv.file_discovery import iter_files_by_extensions
from ihv.indexer_entrypoint_helpers import (
    IndexerRunSettings,
    TypedIndexerEntrypointRequest,
    run_typed_indexer_entrypoint,
)
from ihv.qdrant_payloads import build_code_payload_factory


def index_code_files(settings: IndexerRunSettings) -> dict[str, object]:
    """Index code files into Qdrant.

    Args:
        settings: Shared repository source, Qdrant target, and execution settings.

    Returns:
        Processed, skipped, and failed indexing counts.
    """

    def _index_code_path(
        context: indexing_runtime.IndexingRunContext,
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
            return indexing_results.build_skipped_result(
                error=f"Unsupported language: {meta.language}",
            )

        symbols = extract_python_symbols(code_path, repo_root=settings.root_dir)
        symbol_records = [
            CodeSymbolRecord(
                source_path=symbol.source_path,
                language=symbol.language,
                module=symbol.module,
                symbol_name=symbol.symbol_name,
                symbol_type=symbol.symbol_type,
                line_start=symbol.line_start,
                line_end=symbol.line_end,
                text=symbol.text,
                repo_path=meta.repo_path,
            )
            for symbol in symbols
        ]
        chunks = chunk_code_symbols(
            symbol_records,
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
