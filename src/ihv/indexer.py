"""Index extracted content into Qdrant.

This module contains the main indexing entrypoints used by the repo's scripts.
It supports:

- PDF papers: extract metadata + page text, chunk into parent/child levels, embed,
  and upsert into a Qdrant collection.
- Code files: extract Python symbols, chunk by symbol, embed, and upsert.

State tracking:
    A JSON state file keyed by source path stores mtimes and error status to
    avoid reprocessing unchanged files. Index configuration changes (e.g.
    different chunk sizes or embedding model) will trigger reindex for all files.

Environment variables (optional):
    - `QDRANT_API_KEY`: API key if Qdrant is secured.
    - `FASTEMBED_CACHE_PATH`: Directory used by `fastembed` for model cache.
    - `EMBEDDING_THREADS`: Thread count for `fastembed`.
    - `EMBEDDING_CUDA`: Enable CUDA in `fastembed` ("1"/"true").
    - `EMBEDDING_DEVICE_IDS`: Comma-separated GPU IDs.
    - `EMBEDDING_BATCH_SIZE`: Batch size for embedding.
"""

from __future__ import annotations

from pathlib import Path

from ihv import indexing_runtime
from ihv.chunking import (
    ChunkRecord,
    CodeSymbolRecord,
    PageRecord,
    chunk_code_symbols,
    chunk_pages,
    title_from_source_path,
)
from ihv.code_extract import (
    extract_code_metadata,
    extract_python_symbols,
)
from ihv.file_discovery import iter_files_by_extensions
from ihv.pdf_extract import (
    extract_pdf_metadata,
    extract_pdf_pages,
)
from ihv.qdrant_helpers import (
    QdrantUpsertState,
    build_code_payload_factory,
    build_paper_payload_factory,
    upsert_embedded_chunks,
)


def index_papers(
    *,
    papers_dir: Path,
    qdrant_url: str,
    collection: str,
    embedding_model: str,
    target_tokens: int,
    overlap_tokens: int,
    parent_target_tokens: int | None = None,
    parent_overlap_tokens: int = 0,
    state_path: Path,
    max_files: int | None = None,
    force_reindex: bool = False,
    recreate_collection: bool = False,
) -> dict:
    """Index PDF papers into Qdrant.

    This pipeline:
    - Discovers PDFs in `papers_dir`.
    - Extracts metadata and page text.
    - Chunks into child chunks (and optional parent chunks).
    - Embeds chunk text with `fastembed`.
    - Upserts to Qdrant and records per-file state.

    Args:
        papers_dir: Directory to search for PDFs.
        qdrant_url: Qdrant base URL.
        collection: Qdrant collection name.
        embedding_model: `fastembed` model identifier.
        target_tokens: Target token count for child chunks.
        overlap_tokens: Overlap token count for child chunks.
        parent_target_tokens: If provided (>0), enable parent chunks.
        parent_overlap_tokens: Overlap token count for parent chunks.
        state_path: Path to the JSON state file.
        max_files: Maximum number of files to process.
        force_reindex: Reprocess regardless of mtime/config.
        recreate_collection: Delete and recreate the target collection.

    Returns:
        A dict with processed/skipped/failed counts plus state/collection info.
    """
    file_extensions = [".pdf"]
    current_config = indexing_runtime.build_index_config(
        chunk_schema_version=2,
        embedding_model=embedding_model,
        extra_fields={
            "target_tokens": int(target_tokens),
            "overlap_tokens": int(overlap_tokens),
            "parent_target_tokens": int(parent_target_tokens or 0),
            "parent_overlap_tokens": int(parent_overlap_tokens or 0),
        },
    )

    parent_enabled = bool(parent_target_tokens and parent_target_tokens > 0)

    def _assign_parent_chunk_id(
        *,
        child_page_start: int,
        child_page_end: int,
        parents: list[ChunkRecord],
    ) -> str | None:
        """Choose the best parent chunk for a child chunk.

        The heuristic prefers the parent with the highest page-range overlap.
        Ties break toward the smallest parent span (more specific). If no parent
        overlaps, it chooses the closest-by-start.
        """
        if not parents:
            return None

        best_id: str | None = None
        best_overlap = -1
        best_span = 10**9
        for p in parents:
            overlap = min(child_page_end, p.page_end) - max(child_page_start, p.page_start)
            if overlap < 0:
                overlap = 0
            span = (p.page_end - p.page_start) + 1
            if overlap > best_overlap or (overlap == best_overlap and span < best_span):
                best_overlap = overlap
                best_span = span
                best_id = p.chunk_id

        # If nothing overlaps (rare), fall back to the closest-by-start parent.
        if best_overlap <= 0:
            parents_sorted = sorted(parents, key=lambda p: p.page_start)
            for p in parents_sorted:
                if child_page_start <= p.page_end:
                    return p.chunk_id
            return parents_sorted[-1].chunk_id

        return best_id

    def _index_paper_path(
        context: indexing_runtime.IndexingRunContext,
        pdf_path: Path,
        source_path: str,
        mtime_iso: str,
    ) -> indexing_runtime.IndexingPathResult:
        try:
            with pdf_path.open("rb") as f:
                header = f.read(5)
        except Exception as e:
            return indexing_runtime.IndexingPathResult(
                status="failed",
                doc_id=None,
                chunks=0,
                error=f"Unreadable file: {type(e).__name__}: {e}",
            )

        if not header.startswith(b"%PDF-"):
            return indexing_runtime.IndexingPathResult(
                status="failed",
                doc_id=None,
                chunks=0,
                error="Invalid PDF header (missing %PDF-)",
            )
        meta = extract_pdf_metadata(pdf_path)

        pages = [
            PageRecord(
                source_path=page.source_path,
                page_number=page.page_number,
                text=page.text,
                title=meta.title,
                authors=meta.authors,
                year=meta.year,
                language=meta.language,
            )
            for page in extract_pdf_pages(pdf_path)
        ]
        child_chunks = chunk_pages(
            pages,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
            title=meta.title or title_from_source_path(source_path),
            authors=meta.authors,
            year=meta.year,
            language=meta.language,
            last_modified=mtime_iso,
            chunk_id_kind="child",
        )

        parent_chunks: list[ChunkRecord] = []
        if parent_enabled:
            parent_chunks = chunk_pages(
                pages,
                target_tokens=int(parent_target_tokens or 0),
                overlap_tokens=int(parent_overlap_tokens or 0),
                title=meta.title or title_from_source_path(source_path),
                authors=meta.authors,
                year=meta.year,
                language=meta.language,
                last_modified=mtime_iso,
                chunk_id_kind="parent",
            )

        if not child_chunks and not parent_chunks:
            return indexing_runtime.IndexingPathResult(
                status="processed",
                doc_id=None,
                chunks=0,
            )

        doc_id = (
            child_chunks[0].doc_id
            if child_chunks
            else (parent_chunks[0].doc_id if parent_chunks else None)
        )
        upsert_state = QdrantUpsertState()

        def _upsert_chunks(
            *,
            chunks: list[ChunkRecord],
            level: str,
            parents: list[ChunkRecord] | None = None,
        ) -> None:
            nonlocal upsert_state
            if not chunks:
                return
            build_payload = build_paper_payload_factory(
                level=level,
                target_tokens=target_tokens,
                parent_target_tokens=parent_target_tokens,
                resolve_parent_chunk_id=(
                    None
                    if level == "parent"
                    else lambda chunk: (
                        _assign_parent_chunk_id(
                            child_page_start=chunk.page_start,
                            child_page_end=chunk.page_end,
                            parents=parents,
                        )
                        if parents
                        else None
                    )
                ),
            )

            upsert_state = upsert_embedded_chunks(
                client=context.client,
                collection=collection,
                chunks=chunks,
                embedder=context.embedder,
                batch_size=context.embedding_batch_size,
                build_payload=build_payload,
                doc_id=doc_id,
                state=upsert_state,
            )

        _upsert_chunks(
            chunks=parent_chunks,
            level="parent",
        )
        _upsert_chunks(
            chunks=child_chunks,
            level="child",
            parents=parent_chunks,
        )
        return indexing_runtime.IndexingPathResult(
            status="processed",
            doc_id=doc_id,
            chunks=len(child_chunks),
            extra_fields={"parent_chunks": len(parent_chunks)},
        )

    return indexing_runtime.run_indexer(
        state_path=state_path,
        current_config=current_config,
        qdrant_url=qdrant_url,
        collection=collection,
        embedding_model=embedding_model,
        recreate_collection=recreate_collection,
        paths=iter_files_by_extensions(papers_dir, extensions=file_extensions),
        force_reindex=force_reindex,
        max_files=max_files,
        process_path=_index_paper_path,
    )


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
) -> dict:
    """
    Index code files (functions, classes, methods) into Qdrant.

    Args:
        repo_root: Root directory of repository to index
        qdrant_url: Qdrant server URL
        collection: Collection name
        embedding_model: Embedding model name
        state_path: Path to state file
        extensions: File extensions to index (default: [".py"])
        max_files: Maximum files to process
        force_reindex: Force reindex regardless of mtime
        recreate_collection: Delete and recreate collection

    Returns:
        Dict with processed/skipped/failed counts.
    """
    file_extensions = extensions or [".py"]
    current_config = indexing_runtime.build_index_config(
        chunk_schema_version=3,
        embedding_model=embedding_model,
        extensions=file_extensions,
    )

    def _index_code_path(
        context: indexing_runtime.IndexingRunContext,
        code_path: Path,
        source_path: str,
        mtime_iso: str,
    ) -> indexing_runtime.IndexingPathResult:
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
        if not chunks:
            return indexing_runtime.IndexingPathResult(
                status="processed",
                doc_id=None,
                chunks=0,
            )

        doc_id = chunks[0].doc_id

        upsert_embedded_chunks(
            client=context.client,
            collection=collection,
            chunks=chunks,
            embedder=context.embedder,
            batch_size=context.embedding_batch_size,
            build_payload=build_code_payload_factory(),
            doc_id=doc_id,
        )
        return indexing_runtime.IndexingPathResult(
            status="processed",
            doc_id=doc_id,
            chunks=len(chunks),
        )

    return indexing_runtime.run_indexer(
        state_path=state_path,
        current_config=current_config,
        qdrant_url=qdrant_url,
        collection=collection,
        embedding_model=embedding_model,
        recreate_collection=recreate_collection,
        paths=iter_files_by_extensions(repo_root, extensions=file_extensions),
        force_reindex=force_reindex,
        max_files=max_files,
        process_path=_index_code_path,
    )
