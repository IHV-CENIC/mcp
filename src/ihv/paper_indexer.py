"""Index extracted PDF papers into Qdrant."""

from __future__ import annotations

from pathlib import Path

from ihv import indexing_runtime
from ihv.chunk_models import ChunkRecord, PageRecord
from ihv.chunk_utils import title_from_source_path
from ihv.file_discovery import iter_files_by_extensions
from ihv.indexer_entrypoint_helpers import (
    TypedIndexerEntrypointRequest,
    run_typed_indexer_entrypoint,
)
from ihv.page_chunking import chunk_pages
from ihv.pdf_extract import extract_pdf_metadata, extract_pdf_pages
from ihv.qdrant_payloads import PaperPayloadFactoryRequest, build_paper_payload_factory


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

    Args:
        child_page_start: First page covered by the child chunk.
        child_page_end: Last page covered by the child chunk.
        parents: Parent chunks available for the current document.

    Returns:
        The selected parent chunk identifier, or `None` when no parents exist.
    """
    if not parents:
        return None

    best_id: str | None = None
    best_overlap = -1
    best_span = 10**9
    for parent in parents:
        overlap = min(child_page_end, parent.page_end) - max(
            child_page_start,
            parent.page_start,
        )
        if overlap < 0:
            overlap = 0
        span = (parent.page_end - parent.page_start) + 1
        if overlap > best_overlap or (overlap == best_overlap and span < best_span):
            best_overlap = overlap
            best_span = span
            best_id = parent.chunk_id

    if best_overlap <= 0:
        parents_sorted = sorted(parents, key=lambda parent: parent.page_start)
        for parent in parents_sorted:
            if child_page_start <= parent.page_end:
                return parent.chunk_id
        return parents_sorted[-1].chunk_id

    return best_id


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
) -> dict[str, object]:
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
    parent_enabled = bool(parent_target_tokens and parent_target_tokens > 0)

    def _index_paper_path(
        context: indexing_runtime.IndexingRunContext,
        pdf_path: Path,
        source_path: str,
        mtime_iso: str,
    ) -> indexing_runtime.IndexingPathResult:
        """Validate, extract, and upsert one PDF paper into Qdrant."""
        try:
            with pdf_path.open("rb") as handle:
                header = handle.read(5)
        except Exception as exc:
            return indexing_runtime.IndexingPathResult(
                status="failed",
                doc_id=None,
                chunks=0,
                error=f"Unreadable file: {type(exc).__name__}: {exc}",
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

        doc_id = (
            child_chunks[0].doc_id
            if child_chunks
            else (parent_chunks[0].doc_id if parent_chunks else None)
        )
        parent_payload = build_paper_payload_factory(
            PaperPayloadFactoryRequest(
                level="parent",
                target_tokens=target_tokens,
                parent_target_tokens=parent_target_tokens,
            )
        )
        _, upsert_state = indexing_runtime.upsert_processed_chunks(
            indexing_runtime.ProcessedChunkUpsertRequest(
                context=context,
                collection=collection,
                chunks=parent_chunks,
                build_payload=parent_payload,
                doc_id=doc_id,
            )
        )

        child_payload = build_paper_payload_factory(
            PaperPayloadFactoryRequest(
                level="child",
                target_tokens=target_tokens,
                parent_target_tokens=parent_target_tokens,
                resolve_parent_chunk_id=lambda chunk: (
                    _assign_parent_chunk_id(
                        child_page_start=chunk.page_start,
                        child_page_end=chunk.page_end,
                        parents=parent_chunks,
                    )
                    if parent_chunks
                    else None
                )
            ),
        )
        result, _ = indexing_runtime.upsert_processed_chunks(
            indexing_runtime.ProcessedChunkUpsertRequest(
                context=context,
                collection=collection,
                chunks=child_chunks,
                build_payload=child_payload,
                doc_id=doc_id,
                extra_fields={"parent_chunks": len(parent_chunks)},
                upsert_state=upsert_state,
            )
        )
        return result

    return run_typed_indexer_entrypoint(
        TypedIndexerEntrypointRequest(
            root_dir=papers_dir,
            extensions=None,
            default_extensions=[".pdf"],
            state_path=state_path,
            qdrant_url=qdrant_url,
            collection=collection,
            embedding_model=embedding_model,
            recreate_collection=recreate_collection,
            force_reindex=force_reindex,
            max_files=max_files,
            chunk_schema_version=2,
            extra_config_fields={
                "target_tokens": int(target_tokens),
                "overlap_tokens": int(overlap_tokens),
                "parent_target_tokens": int(parent_target_tokens or 0),
                "parent_overlap_tokens": int(parent_overlap_tokens or 0),
            },
            include_extensions_in_config=False,
            discover_paths=iter_files_by_extensions,
            process_path=_index_paper_path,
        )
    )


__all__ = ["index_papers"]
