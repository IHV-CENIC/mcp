"""PDF text and metadata extraction.

This module wraps `pypdf` to provide:

- Per-page text extraction for downstream chunking/indexing.
- Lightweight metadata extraction with defensive parsing.

The metadata extractor is intentionally conservative: PDF metadata is often
malformed in the wild, so we prefer raw dictionary values when available and
fall back to filename heuristics for the publication year.
"""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader  # pyright: ignore[reportMissingImports]


LOGGER = logging.getLogger(__name__)


def _extract_page_with_poppler(path: Path, page_number: int) -> str:
    """Read one failed page through a bounded, read-only parser fallback."""
    result = subprocess.run(
        [
            "pdftotext",
            "-f",
            str(page_number),
            "-l",
            str(page_number),
            "-layout",
            str(path.resolve()),
            "-",
        ],
        capture_output=True,
        check=True,
        timeout=20,
    )
    return result.stdout.decode("utf-8", errors="replace").strip(" \t\r\n\f")


def _replace_invalid_unicode_surrogates(text: str) -> str:
    """Replace code points that cannot be encoded as valid UTF-8.

    Malformed PDF character maps can make pypdf emit lone UTF-16 surrogate code points.
    Rust-backed tokenizers reject those otherwise string-typed inputs, so normalize them at
    the extraction boundary while preserving the surrounding page text.

    Args:
        text: Extracted PDF page text.

    Returns:
        Text with each surrogate replaced by the Unicode replacement character.
    """

    return "".join(
        "\N{REPLACEMENT CHARACTER}" if 0xD800 <= ord(character) <= 0xDFFF else character
        for character in text
    )


@dataclass(frozen=True)
class PdfPageText:
    """A single extracted page of text.

    Attributes:
        source_path: POSIX path to the PDF file.
        page_number: 1-based page number.
        text: Extracted text for that page (may be empty).
    """

    source_path: str
    page_number: int  # 1-based
    text: str


@dataclass(frozen=True)
class PdfDocumentMeta:
    """Document-level metadata extracted from a PDF.

    Attributes:
        source_path: POSIX path to the PDF file.
        title: Title if available.
        authors: List of authors if available.
        year: Best-effort publication/creation year.
        language: Language if known (currently not detected).
    """

    source_path: str
    title: str | None
    authors: list[str] | None
    year: int | None
    language: str | None


def extract_pdf_metadata(pdf_path: str | Path) -> PdfDocumentMeta:
    """Extract metadata from a PDF.

    The implementation prefers raw dictionary values from `pypdf` when
    available because metadata fields (especially dates) are frequently
    malformed and can trigger parsing errors.

    Args:
        pdf_path: Path to a PDF file.

    Returns:
        A `PdfDocumentMeta` record with best-effort fields.
    """
    path = Path(pdf_path)
    try:
        reader = PdfReader(str(path), strict=False)
    except TypeError:
        reader = PdfReader(str(path))

    try:
        meta = reader.metadata
    except Exception:
        meta = None

    title = None
    author = None
    creation_date = None

    if meta is not None:
        # Prefer raw dictionary values to avoid pypdf trying to parse
        # malformed dates from metadata.
        title = meta.get("/Title") or getattr(meta, "title", None)
        author = meta.get("/Author") or getattr(meta, "author", None)
        creation_date = meta.get("/CreationDate")

    title_str = str(title).strip() if title else None
    author_str = str(author).strip() if author else None

    authors_list: list[str] | None = None
    if author_str:
        if ";" in author_str:
            parts = [p.strip() for p in author_str.split(";")]
            authors_list = [p for p in parts if p]
        else:
            authors_list = [author_str]

    year = None
    creation_str = str(creation_date) if creation_date else ""
    match = re.search(r"\b(19\d{2}|20\d{2})\b", creation_str)
    if match:
        year = int(match.group(1))
    else:
        filename_match = re.search(r"\b(19\d{2}|20\d{2})\b", path.name)
        if filename_match:
            year = int(filename_match.group(1))

    return PdfDocumentMeta(
        source_path=str(path.as_posix()),
        title=title_str,
        authors=authors_list,
        year=year,
        language=None,
    )


def extract_pdf_pages(pdf_path: str | Path) -> list[PdfPageText]:
    """Extract per-page text content from a PDF.

    Args:
        pdf_path: Path to a PDF file.

    Returns:
        A list of `PdfPageText` records ordered by page number.
    """
    path = Path(pdf_path)
    try:
        reader = PdfReader(str(path), strict=False)
    except TypeError:
        reader = PdfReader(str(path))

    pages: list[PdfPageText] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = _replace_invalid_unicode_surrogates(page.extract_text() or "")
        except Exception as exc:
            try:
                text = _extract_page_with_poppler(path, i)
            except (OSError, subprocess.SubprocessError) as fallback_error:
                LOGGER.warning(
                    "PDF page %s fallback failed for %s: %s",
                    i,
                    path,
                    type(fallback_error).__name__,
                )
                text = ""
            if text:
                LOGGER.info(
                    "Recovered PDF page %s from %s with Poppler after %s: %s",
                    i,
                    path,
                    type(exc).__name__,
                    exc,
                )
            else:
                LOGGER.warning(
                    "Could not extract PDF page %s from %s: %s: %s",
                    i,
                    path,
                    type(exc).__name__,
                    exc,
                )
        pages.append(
            PdfPageText(
                source_path=str(path.as_posix()),
                page_number=i,
                text=text,
            )
        )
    return pages
