"""Index PDF metadata and hierarchical text chunks through shared run state.

Validate the file header before opening metadata and page readers. The shared
runtime records per-file exceptions as failed results. Parent chunks precede
child chunks and share one document replacement state.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

from ihv import indexing_results, indexing_upsert
from ihv.indexing_progress import IndexingRunContext, can_reuse_indexed_path
from ihv.indexing_state import build_index_config, load_state
from ihv.chunk_models import ChunkRecord, PageRecord
from ihv.chunk_source import title_from_source_path
from ihv.file_discovery import iter_files_by_extensions
from ihv.indexing_runtime import (
    IndexerRunSettings,
    IndexingRunRequest,
    run_indexer,
)
from ihv.page_chunking import chunk_pages
from ihv.pdf_extract import extract_pdf_metadata, extract_pdf_pages
from ihv.qdrant_payload_factories import (
    PaperPayloadFactoryRequest,
    build_paper_payload_factory,
)
from common.values.time_helpers import format_file_mtime_utc


_PDF_EXTENSIONS = (".pdf",)
_PAPER_CHUNK_SCHEMA_VERSION = 2


def _assign_parent_chunk_id(
    *,
    child_page_start: int,
    child_page_end: int,
    parents: list[ChunkRecord],
) -> str | None:
    """Choose the best parent chunk for a child chunk.

    Score overlap as the smaller end minus the larger start, clamped at zero.
    Positive ties prefer the smallest inclusive parent span. With no positive
    overlap, sort parents by starting page. Choose the first whose ending page
    reaches the child's start, or the final parent when all parents end earlier.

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


@dataclass(frozen=True)
class PaperIndexRequest:
    """Configure hierarchical PDF chunking and indexing for one run.

    Args:
        run: Shared source, Qdrant target, and incremental execution settings.
        target_tokens: Target token count for child chunks.
        overlap_tokens: Overlap token count for child chunks.
        parent_target_tokens: Optional target that enables hierarchical parent chunks.
        parent_overlap_tokens: Overlap token count for parent chunks.
    """

    run: IndexerRunSettings
    target_tokens: int
    overlap_tokens: int
    parent_target_tokens: int | None = None
    parent_overlap_tokens: int = 0


def _chunk_config(request: PaperIndexRequest) -> dict[str, object]:
    return {
        "target_tokens": int(request.target_tokens),
        "overlap_tokens": int(request.overlap_tokens),
        "parent_target_tokens": int(request.parent_target_tokens or 0),
        "parent_overlap_tokens": int(request.parent_overlap_tokens or 0),
    }


def check_paper_index(
    request: PaperIndexRequest, *, synchronized_paths: set[Path] | None = None
) -> dict[str, int | bool]:
    """Count PDFs that need indexing without opening clients or updating progress.

    If provided, synchronized paths are relative to the papers directory. The
    discovered files must match that inventory exactly.
    """
    run = request.run
    if run.max_files is not None:
        raise ValueError("The reference index check requires a full scan.")
    if not run.root_dir.is_dir():
        raise ValueError("The papers directory does not exist or is not a directory.")

    state = load_state(run.state_path)
    docs = state.get("docs")
    if not isinstance(docs, dict) or not all(isinstance(doc, dict) for doc in docs.values()):
        raise ValueError("The reference index checkpoint has invalid document entries.")
    config_matches = state.get("index_config") == build_index_config(
        chunk_schema_version=_PAPER_CHUNK_SCHEMA_VERSION,
        embedding_model=run.embedding_model,
        extra_fields=_chunk_config(request),
    )
    paths = iter_files_by_extensions(
        run.root_dir,
        extensions=run.extensions if run.extensions is not None else _PDF_EXTENSIONS,
    )
    pdfs = reusable = 0
    discovered: set[Path] = set()
    for path in paths:
        if synchronized_paths is not None:
            discovered.add(path.relative_to(run.root_dir))
        pdfs += 1
        reusable += can_reuse_indexed_path(
            docs.get(path.as_posix()),
            mtime_iso=format_file_mtime_utc(path.stat().st_mtime),
            config_changed=not config_matches,
            force_reindex=run.force_reindex,
        )
    if synchronized_paths is not None and discovered != synchronized_paths:
        raise ValueError("The staged PDF paths differ from the source comparison.")
    to_index = pdfs - reusable
    return {
        "pdfs": pdfs,
        "reusable": reusable,
        "to_index": to_index,
        "checkpoint_errors": sum(bool(doc.get("error")) for doc in docs.values()),
        "config_matches": config_matches,
        "needs_indexing": not config_matches or to_index > 0 or run.recreate_collection,
    }


def index_papers(request: PaperIndexRequest) -> dict[str, object]:
    """Index PDF papers into Qdrant.

    Read metadata before page text and reuse those fields at both chunk levels.
    A positive parent target enables parent chunks. Upsert parents before children
    with shared replacement state. A valid PDF with no extracted text can finish
    as a processed file with zero chunks. Setup and checkpoint errors propagate.

    Args:
        request: Shared run settings plus child and optional parent chunking policy.

    Returns:
        A dict with processed/skipped/failed counts plus state/collection info.
    """
    parent_enabled = bool(request.parent_target_tokens and request.parent_target_tokens > 0)

    def _index_paper_path(
        context: IndexingRunContext,
        pdf_path: Path,
        source_path: str,
        mtime_iso: str,
    ) -> indexing_results.IndexingPathResult:
        """Validate, extract, and upsert one PDF paper into Qdrant.

        Args:
            context: Shared indexing runtime with the embedder and Qdrant client.
            pdf_path: Local PDF being processed.
            source_path: Stable source identifier recorded in the payload.
            mtime_iso: Last-modified timestamp used for incremental state.

        Returns:
            Processed or failed result for the PDF path.
        """
        try:
            with pdf_path.open("rb") as handle:
                header = handle.read(5)
        except Exception as exc:
            return indexing_results.build_unprocessed_result(
                status="failed",
                error=f"Unreadable file: {type(exc).__name__}: {exc}",
            )

        if not header.startswith(b"%PDF-"):
            return indexing_results.build_unprocessed_result(
                status="failed",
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
        chunk_document = partial(
            chunk_pages,
            pages,
            title=meta.title or title_from_source_path(source_path),
            authors=meta.authors,
            year=meta.year,
            language=meta.language,
            last_modified=mtime_iso,
        )
        child_chunks = chunk_document(
            target_tokens=request.target_tokens,
            overlap_tokens=request.overlap_tokens,
            chunk_id_kind="child",
        )

        parent_chunks: list[ChunkRecord] = []
        if parent_enabled:
            parent_chunks = chunk_document(
                target_tokens=int(request.parent_target_tokens or 0),
                overlap_tokens=int(request.parent_overlap_tokens or 0),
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
                target_tokens=request.target_tokens,
                parent_target_tokens=request.parent_target_tokens,
            )
        )
        _, upsert_state = indexing_upsert.upsert_processed_chunks(
            indexing_upsert.ProcessedChunkUpsertRequest(
                context=context,
                collection=request.run.collection,
                chunks=parent_chunks,
                build_payload=parent_payload,
                doc_id=doc_id,
            )
        )

        child_payload = build_paper_payload_factory(
            PaperPayloadFactoryRequest(
                level="child",
                target_tokens=request.target_tokens,
                parent_target_tokens=request.parent_target_tokens,
                resolve_parent_chunk_id=lambda chunk: (
                    _assign_parent_chunk_id(
                        child_page_start=chunk.page_start,
                        child_page_end=chunk.page_end,
                        parents=parent_chunks,
                    )
                    if parent_chunks
                    else None
                ),
            ),
        )
        return indexing_upsert.upsert_processed_chunk_result(
            indexing_upsert.ProcessedChunkUpsertRequest(
                context=context,
                collection=request.run.collection,
                chunks=child_chunks,
                build_payload=child_payload,
                doc_id=doc_id,
                extra_fields={"parent_chunks": len(parent_chunks)},
                upsert_state=upsert_state,
            )
        )

    return run_indexer(
        IndexingRunRequest(
            run=request.run,
            default_extensions=_PDF_EXTENSIONS,
            chunk_schema_version=_PAPER_CHUNK_SCHEMA_VERSION,
            extra_config_fields=_chunk_config(request),
            include_extensions_in_config=False,
            discover_paths=iter_files_by_extensions,
            process_path=_index_paper_path,
        )
    )


__all__ = ["PaperIndexRequest", "check_paper_index", "index_papers"]
