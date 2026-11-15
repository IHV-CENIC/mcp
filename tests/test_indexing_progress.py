"""Regression tests for incremental MCP indexing progress helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ihv.indexing_progress import (
    IndexingRunContext,
)
from ihv.indexing_results import IndexingPathResult


def _context(
    tmp_path: Path,
    *,
    docs: dict[str, object] | None = None,
    config_changed: bool = False,
) -> IndexingRunContext:
    """Build a minimal progress context for focused state assertions."""
    state = {"docs": docs or {}}
    return IndexingRunContext(
        state_path=tmp_path / "state.json",
        state=state,
        docs=state["docs"],
        config_changed=config_changed,
        embedder=object(),
        embedding_batch_size=8,
        client=object(),
    )


def test_should_skip_indexing_path_requires_unchanged_error_free_state(
    tmp_path: Path,
) -> None:
    """Skip only when the persisted path is unchanged and has no error."""
    context = _context(
        tmp_path,
        docs={"source.md": {"mtime": "same", "error": None}},
    )

    assert (
        context.should_skip(
            source_path="source.md",
            mtime_iso="same",
            force_reindex=False,
        )
        is True
    )
    assert (
        context.should_skip(
            source_path="source.md",
            mtime_iso="same",
            force_reindex=True,
        )
        is False
    )

    context.config_changed = True
    assert (
        context.should_skip(
            source_path="source.md",
            mtime_iso="same",
            force_reindex=False,
        )
        is False
    )


def test_persist_indexing_result_writes_document_state(tmp_path: Path) -> None:
    """Persist standard result fields and caller-provided extra fields."""
    context = _context(tmp_path)

    context.record_result(
        source_path="source.md",
        mtime_iso="2026-07-10T00:00:00Z",
        result=IndexingPathResult(
            status="processed",
            doc_id="doc-1",
            chunks=3,
            extra_fields={"kind": "markdown"},
        ),
    )

    expected = {
        "mtime": "2026-07-10T00:00:00Z",
        "doc_id": "doc-1",
        "chunks": 3,
        "kind": "markdown",
    }
    assert context.docs["source.md"] == expected
    persisted = json.loads(context.state_path.read_text(encoding="utf-8"))
    assert persisted["docs"]["source.md"] == expected


def test_context_rejects_failed_results_without_error(
    tmp_path: Path,
) -> None:
    """Reject a failed result before writing any document progress."""
    context = _context(tmp_path)

    with pytest.raises(ValueError, match="require an error message"):
        context.record_result(
            source_path="source.md",
            mtime_iso="same",
            result=IndexingPathResult(
                status="failed",
                doc_id=None,
                chunks=0,
            ),
        )
