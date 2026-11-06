"""Extract document metadata and recover individual PDF text pages.

Paper indexing and the page-JSONL command use these readers independently.
Metadata uses raw PDF fields when available. Page text uses pypdf first, with a
bounded Poppler retry only after extraction raises. Pages that both parsers
cannot read keep their numbers and empty text. Empty image-only pages do not
start OCR or a retry.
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
    """Read one failed page with a bounded Poppler subprocess.

    Args:
        path: Source PDF, resolved to an absolute path for the command.
        page_number: One-based page to read with layout preservation.

    Returns:
        UTF-8 text with invalid bytes replaced and outer whitespace removed.

    Raises:
        OSError: If the subprocess cannot start.
        subprocess.SubprocessError: If Poppler fails or exceeds 20 seconds.
    """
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
    """Read raw metadata fields without requiring valid PDF date objects.

    A failed metadata-property read keeps filename year inference. Reader
    construction errors still propagate. Split a nonempty author string at semicolons.
    Match a standalone four-digit year in the creation value, then the filename.
    Language detection is not performed.

    Args:
        pdf_path: Path to a PDF file.

    Returns:
        Document fields and the input path in POSIX form. Missing fields remain
        ``None``. The path is not resolved to an absolute path.

    Raises:
        OSError: If the source PDF cannot be opened.
        pypdf.errors.PdfReadError: If reader construction rejects the PDF.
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
    """Read ordered PDF pages while keeping failures local to text extraction.

    Keep healthy pypdf text, including its whitespace, and replace lone Unicode
    surrogates. An extraction exception starts the 20-second Poppler fallback.
    A failed fallback leaves empty text and logs a warning. Reader construction
    and page-enumeration errors can stop the document before per-page recovery.

    Args:
        pdf_path: Path to a PDF file.

    Returns:
        One record per enumerated page, with its original one-based number and
        input path. Empty text does not imply that the source page is empty.

    Raises:
        OSError: If the source PDF cannot be opened.
        pypdf.errors.PdfReadError: If opening or enumerating the PDF fails.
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
