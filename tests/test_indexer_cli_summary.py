"""Regression tests for MCP indexer CLI summary formatting."""

from __future__ import annotations

import pytest

from ihv.indexer_cli_summary import format_index_summary_lines


def index_result() -> dict[str, object]:
    """Return a representative indexer result payload."""
    return {
        "processed": 2,
        "skipped": 1,
        "failed": 0,
        "collection": "docs",
        "state_path": "state.json",
    }


def test_format_index_summary_lines_builds_single_line_summary() -> None:
    """Render compact CLI summaries without the parser framework module."""
    assert format_index_summary_lines(
        index_result(),
        style="single-line",
        label="Done",
    ) == [
        "Done: processed=2, skipped=1, failed=0, collection=docs, state=state.json",
    ]


def test_format_index_summary_lines_builds_multiline_summary_without_failed() -> None:
    """Render multiline summaries while honoring the failed-count toggle."""
    assert format_index_summary_lines(
        index_result(),
        style="multiline",
        label="Done",
        include_failed=False,
    ) == [
        "",
        "Done:",
        "  Processed: 2",
        "  Skipped: 1",
        "  State: state.json",
        "  Collection: docs",
    ]


def test_format_index_summary_lines_rejects_unknown_style() -> None:
    """Keep unsupported summary styles explicit in the summary owner."""
    with pytest.raises(ValueError, match="Unsupported summary style: compact"):
        format_index_summary_lines(index_result(), style="compact", label="Done")
