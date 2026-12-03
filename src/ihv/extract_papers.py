"""Extract per-page text and metadata from PDFs into JSONL.

Run from the repository root with ``PYTHONPATH=src:../ihv python -m ihv.extract_papers``.
The command walks the configured paper directory and writes one JSON object per page for
downstream :mod:`ihv.chunk_pages` and embedding steps.

Metadata is read before page text. Per-page parser recovery belongs to
:mod:`ihv.pdf_extract`. Document-level errors stop this command and retain earlier
writes. Opening the output truncates an existing file before discovery starts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    """Extract per-page text and metadata from PDFs into JSONL.

    Copy document metadata onto every page, including empty page placeholders.
    Create the output parent directory and write UTF-8 records in discovery order.
    A later failure leaves earlier records in the output file.

    Returns:
        Zero after every discovered PDF has been written.

    Raises:
        OSError: If inputs or output files cannot be opened or written.
        pypdf.errors.PdfReadError: If a document cannot be opened or enumerated.
    """
    from ihv.file_discovery import iter_files_by_extensions
    from ihv.pdf_extract import (
        extract_pdf_metadata,
        extract_pdf_pages,
    )

    parser = argparse.ArgumentParser(description="Extract per-page text from PDFs.")
    parser.add_argument(
        "--papers-dir",
        default="papers",
        help="Directory containing PDFs",
    )
    parser.add_argument(
        "--out",
        default="data/pages.jsonl",
        help="Output JSONL path (one record per page)",
    )

    args = parser.parse_args()

    papers_dir = Path(args.papers_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count_pages = 0
    count_files = 0
    file_extensions = [".pdf"]

    with out_path.open("w", encoding="utf-8") as f:
        for pdf_path in iter_files_by_extensions(papers_dir, extensions=file_extensions):
            count_files += 1
            meta = extract_pdf_metadata(pdf_path)
            for page in extract_pdf_pages(pdf_path):
                record = {
                    "source_path": page.source_path,
                    "page_number": page.page_number,
                    "text": page.text,
                    "title": meta.title,
                    "authors": meta.authors,
                    "year": meta.year,
                    "language": meta.language,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count_pages += 1

    print(f"Extracted {count_pages} pages from {count_files} PDFs -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
