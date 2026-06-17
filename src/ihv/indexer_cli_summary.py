"""Summary rendering helpers for MCP indexer CLI entrypoints."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def format_index_summary_lines(
    result: Mapping[str, Any],
    *,
    style: str,
    label: str,
    include_failed: bool = True,
) -> list[str]:
    """Format a normalized indexing summary as printable lines.

    Args:
        result: Indexing result mapping returned by an indexer CLI callback.
        style: Summary output style, either ``single-line`` or ``multiline``.
        label: Human-readable label used at the start of the summary.
        include_failed: Whether to include the failed count when present.

    Returns:
        Printable summary lines without trailing newlines.

    Raises:
        ValueError: Raised when ``style`` is not supported.
    """
    if style == "single-line":
        parts = [
            f"processed={result['processed']}",
            f"skipped={result['skipped']}",
        ]
        if include_failed and "failed" in result:
            parts.append(f"failed={result['failed']}")
        parts.extend(
            [
                f"collection={result['collection']}",
                f"state={result['state_path']}",
            ]
        )
        return [f"{label}: {', '.join(parts)}"]

    if style == "multiline":
        lines = [
            "",
            f"{label}:",
            f"  Processed: {result['processed']}",
            f"  Skipped: {result['skipped']}",
        ]
        if include_failed and "failed" in result:
            lines.append(f"  Failed: {result['failed']}")
        lines.extend(
            [
                f"  State: {result['state_path']}",
                f"  Collection: {result['collection']}",
            ]
        )
        return lines

    raise ValueError(f"Unsupported summary style: {style}")


def print_index_summary(
    result: Mapping[str, Any],
    *,
    style: str,
    label: str,
    include_failed: bool = True,
) -> None:
    """Print a normalized indexing summary for CLI entrypoints.

    Args:
        result: Indexing result mapping returned by an indexer CLI callback.
        style: Summary output style, either ``single-line`` or ``multiline``.
        label: Human-readable label used at the start of the summary.
        include_failed: Whether to include the failed count when present.
    """
    for line in format_index_summary_lines(
        result,
        style=style,
        label=label,
        include_failed=include_failed,
    ):
        print(line)


__all__ = [
    "format_index_summary_lines",
    "print_index_summary",
]
