"""Chunk extracted page text into retrieval chunks.

Run from the repository root with ``PYTHONPATH=src:../ihv python -m ihv.chunk_pages``.
It reads page JSONL produced by :mod:`ihv.extract_papers`, groups records by source PDF, and
emits chunk JSONL suitable for embedding and Qdrant upsert.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ihv.chunk_models import PageRecord
from ihv.chunk_source import title_from_source_path
from ihv.jsonl_records import iter_jsonl_records
from ihv.page_chunking import chunk_pages
from common.values.time_helpers import format_file_mtime_utc as _format_file_mtime_utc


def main() -> int:
    """Chunk extracted PDF pages into overlapping text chunks.

    Reads JSONL page records from :mod:`ihv.extract_papers`, groups by source PDF, and writes
    JSONL chunk records suitable for embedding and upsert.
    """

    args = _parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    grouped = _pages_by_source(Path(args.pages))
    count_chunks = 0
    with out_path.open("w", encoding="utf-8") as out:
        for source_path, pages in sorted(grouped.items(), key=lambda item: item[0]):
            for chunk in _document_chunks(
                source_path,
                pages,
                target_tokens=args.target_tokens,
                overlap_tokens=args.overlap_tokens,
            ):
                out.write(json.dumps(chunk.__dict__, ensure_ascii=False) + "\n")
                count_chunks += 1

    print(f"Wrote {count_chunks} chunks from {len(grouped)} docs -> {out_path}")
    return 0


def _parse_args() -> argparse.Namespace:
    """Parse the input and output paths and the chunking window."""

    parser = argparse.ArgumentParser(
        description=("Chunk extracted PDF pages into overlapping text chunks.")
    )
    parser.add_argument(
        "--pages",
        default="data/pages.jsonl",
        help="Input JSONL path produced by ihv.extract_papers",
    )
    parser.add_argument(
        "--out",
        default="data/chunks.jsonl",
        help="Output JSONL path (one record per chunk)",
    )
    parser.add_argument("--target-tokens", type=int, default=900)
    parser.add_argument("--overlap-tokens", type=int, default=150)
    return parser.parse_args()


def _pages_by_source(pages_path: Path) -> dict[str, list[PageRecord]]:
    """Group the extracted page records by the document each came from.

    Chunks overlap across page boundaries, so a document has to be chunked whole
    rather than page by page.

    Args:
        pages_path: JSONL page records produced by the extractor.

    Returns:
        The page records for each source document, keyed by its path.
    """

    grouped: dict[str, list[PageRecord]] = defaultdict(list)
    for record in iter_jsonl_records(pages_path):
        grouped[record["source_path"]].append(
            PageRecord(
                source_path=record["source_path"],
                page_number=int(record["page_number"]),
                text=record.get("text", ""),
                title=record.get("title"),
                authors=record.get("authors"),
                year=record.get("year"),
                language=record.get("language"),
            )
        )
    return grouped


def _document_chunks(
    source_path: str,
    pages: list[PageRecord],
    *,
    target_tokens: int,
    overlap_tokens: int,
) -> list[Any]:
    """Chunk one document's pages, carrying its metadata onto every chunk.

    The pages are sorted before chunking, because the overlap window spans page
    boundaries and out-of-order pages would splice unrelated text. The first page
    supplies the document metadata, and a document with no recorded title falls back
    to one derived from its path. A source file that is gone reports no modification
    time rather than failing the run.

    Args:
        source_path: Path the pages were extracted from.
        pages: That document's page records, in any order.
        target_tokens: Chunk size the chunker aims for.
        overlap_tokens: Overlap the chunker keeps between chunks.

    Returns:
        The document's chunks, in reading order.
    """

    pages_sorted = sorted(pages, key=lambda page: page.page_number)
    try:
        mtime = Path(source_path).stat().st_mtime
    except FileNotFoundError:
        mtime = 0.0
    first_page = pages_sorted[0]
    return chunk_pages(
        pages_sorted,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
        title=first_page.title or title_from_source_path(source_path),
        authors=first_page.authors,
        year=first_page.year,
        language=first_page.language,
        last_modified=_format_file_mtime_utc(mtime),
    )


if __name__ == "__main__":
    raise SystemExit(main())
