"""Index extracted code symbols into Qdrant."""

from __future__ import annotations

from pathlib import Path

from ihv import indexing_runtime
from ihv.artifact_chunking import chunk_code_symbols
from ihv.chunk_models import CodeSymbolRecord
from ihv.code_extract import extract_code_metadata, extract_python_symbols
from ihv.file_discovery import iter_files_by_extensions
from ihv.indexer_entrypoint_helpers import (
    TypedIndexerEntrypointRequest,
    run_typed_indexer_entrypoint,
)
from ihv.qdrant_payloads import build_code_payload_factory


def index_code_files(
    *,
    repo_root: Path,
    qdrant_url: str,
    collection: str,
    embedding_model: str,
    state_path: Path,
    extensions: list[str] | None = None,
    max_files: int | None = None,
    force_reindex: bool = False,
    recreate_collection: bool = False,
) -> dict[str, object]:
    """Index code files into Qdrant.

    Args:
        repo_root: Root directory of the repository to index.
        qdrant_url: Qdrant server URL.
        collection: Collection name.
        embedding_model: Embedding model name.
        state_path: Path to the persisted state file.
        extensions: File extensions to index, defaulting to Python files.
        max_files: Maximum files to process.
        force_reindex: Force reindex regardless of mtime.
        recreate_collection: Delete and recreate the collection.

    Returns:
        Processed, skipped, and failed indexing counts.
    """

    def _index_code_path(
        context: indexing_runtime.IndexingRunContext,
        code_path: Path,
        source_path: str,
        mtime_iso: str,
    ) -> indexing_runtime.IndexingPathResult:
        """Extract Python symbols from one source file and upsert their chunks into Qdrant."""
        meta = extract_code_metadata(code_path, repo_root=repo_root)
        if meta.language != "python":
            return indexing_runtime.IndexingPathResult(
                status="skipped",
                doc_id=None,
                chunks=0,
                error=f"Unsupported language: {meta.language}",
            )

        symbols = extract_python_symbols(code_path, repo_root=repo_root)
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
        result, _ = indexing_runtime.upsert_processed_chunks(
            indexing_runtime.ProcessedChunkUpsertRequest(
                context=context,
                collection=collection,
                chunks=chunks,
                build_payload=build_code_payload_factory(),
            )
        )
        return result

    return run_typed_indexer_entrypoint(
        TypedIndexerEntrypointRequest(
            root_dir=repo_root,
            extensions=extensions,
            default_extensions=[".py"],
            state_path=state_path,
            qdrant_url=qdrant_url,
            collection=collection,
            embedding_model=embedding_model,
            recreate_collection=recreate_collection,
            force_reindex=force_reindex,
            max_files=max_files,
            chunk_schema_version=3,
            discover_paths=iter_files_by_extensions,
            process_path=_index_code_path,
        )
    )


__all__ = ["index_code_files"]
