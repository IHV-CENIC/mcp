"""Chunk extracted page text into retrieval chunks.

Run from the repository root with ``PYTHONPATH=mcp/src python -m ihv.chunk_pages``.
It reads page JSONL produced by :mod:`ihv.extract_papers`, groups records by source PDF, and
emits chunk JSONL suitable for embedding and Qdrant upsert.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ihv.chunk_models import PageRecord
from ihv.chunk_source import title_from_source_path
from ihv.jsonl_records import iter_jsonl_records
from ihv.page_chunking import chunk_pages
from scripts.time_helpers import format_file_mtime_utc as _format_file_mtime_utc


def main() -> int:
    """Chunk extracted PDF pages into overlapping text chunks.

    Reads JSONL page records from :mod:`ihv.extract_papers`, groups by source PDF, and writes
    JSONL chunk records suitable for embedding and upsert.
    """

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

    args = parser.parse_args()

    pages_path = Path(args.pages)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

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

    count_chunks = 0
    count_docs = 0

    with out_path.open("w", encoding="utf-8") as out:
        sorted_items = sorted(grouped.items(), key=lambda item: item[0])
        for source_path, pages in sorted_items:
            count_docs += 1
            pages_sorted = sorted(pages, key=lambda p: p.page_number)

            try:
                mtime = Path(source_path).stat().st_mtime
            except FileNotFoundError:
                mtime = 0.0

            first_title = pages_sorted[0].title
            if first_title:
                doc_title = first_title
            else:
                doc_title = title_from_source_path(source_path)
            doc_authors = pages_sorted[0].authors
            doc_year = pages_sorted[0].year
            doc_language = pages_sorted[0].language

            chunks = chunk_pages(
                pages_sorted,
                target_tokens=args.target_tokens,
                overlap_tokens=args.overlap_tokens,
                title=doc_title,
                authors=doc_authors,
                year=doc_year,
                language=doc_language,
                last_modified=_format_file_mtime_utc(mtime),
            )

            for chunk in chunks:
                line = json.dumps(chunk.__dict__, ensure_ascii=False)
                out.write(line + "\n")
                count_chunks += 1

    print(f"Wrote {count_chunks} chunks from {count_docs} docs -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
