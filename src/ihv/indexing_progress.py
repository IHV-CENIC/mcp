"""Persist incremental indexer progress and validate per-path results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ihv.indexing_results import IndexingPathResult
from ihv.indexing_state import save_state


@dataclass
class IndexingRunContext:
    """Shared runtime state for a single indexer invocation.

    Attributes:
        state_path: Path to the persisted indexer state file.
        state: Loaded mutable state dictionary for the current run.
        docs: Convenience reference to `state["docs"]`.
        config_changed: Whether the current index config differs from persisted state.
        embedder: Text embedding runtime used for upsert operations.
        embedding_batch_size: Batch size forwarded to the embedding runtime.
        client: Qdrant client configured for the current indexing run.
    """

    state_path: Path
    state: dict[str, Any]
    docs: dict[str, Any]
    config_changed: bool
    embedder: Any
    embedding_batch_size: int
    client: Any


def should_skip_indexing_path(
    context: IndexingRunContext,
    *,
    source_path: str,
    mtime_iso: str,
    force_reindex: bool,
) -> bool:
    """Return whether an unchanged source can be skipped for this run.

    Args:
        context: Shared indexing runtime context.
        source_path: Source path being considered for indexing.
        mtime_iso: Current source modification time in normalized UTC form.
        force_reindex: Whether the caller requested a full reindex regardless of state.

    Returns:
        `True` when persisted state shows the source is unchanged and error-free.
    """
    previous = context.docs.get(source_path)
    return (
        not force_reindex
        and not context.config_changed
        and isinstance(previous, dict)
        and previous.get("mtime") == mtime_iso
        and not previous.get("error")
    )


def persist_doc_state(
    context: IndexingRunContext,
    *,
    source_path: str,
    mtime_iso: str,
    doc_id: str | None,
    chunks: int,
    error: str | None = None,
    extra_fields: dict[str, object] | None = None,
) -> None:
    """Write one document's state entry and persist the state file.

    Args:
        context: Shared indexing runtime context whose state should be updated.
        source_path: Source path being recorded.
        mtime_iso: Current source modification time in normalized UTC form.
        doc_id: Persisted document identifier, if one exists.
        chunks: Number of generated chunks for the source path.
        error: Optional failure or skip reason.
        extra_fields: Optional extra state fields for this document.
    """
    doc_state: dict[str, object] = {
        "mtime": mtime_iso,
        "doc_id": doc_id,
        "chunks": chunks,
    }
    if extra_fields:
        doc_state.update(extra_fields)
    if error is not None:
        doc_state["error"] = error

    context.docs[source_path] = doc_state
    save_state(context.state_path, context.state)


def persist_indexing_result(
    context: IndexingRunContext,
    *,
    source_path: str,
    mtime_iso: str,
    result: IndexingPathResult,
) -> None:
    """Persist one path result after validating its state payload.

    Args:
        context: Shared indexing runtime context whose state should be updated.
        source_path: Source path associated with the result.
        mtime_iso: Current source modification time in normalized UTC form.
        result: Processed, skipped, or failed result to persist.

    Raises:
        ValueError: If a failed result does not include an error message.
    """
    if result.status == "failed" and result.error is None:
        raise ValueError("failed indexing results require an error message")
    persist_doc_state(
        context,
        source_path=source_path,
        mtime_iso=mtime_iso,
        doc_id=result.doc_id,
        chunks=result.chunks,
        error=result.error,
        extra_fields=result.extra_fields,
    )


def increment_indexing_count(counts: dict[str, int], status: str) -> None:
    """Increment the counter for a known indexing result status.

    Args:
        counts: Mutable run counters keyed by indexing result status.
        status: Result status whose counter should be incremented.

    Raises:
        ValueError: If `status` is not represented in `counts`.
    """
    if status not in counts:
        raise ValueError(f"unknown indexing status: {status}")
    counts[status] += 1


__all__ = [
    "IndexingRunContext",
    "increment_indexing_count",
    "persist_doc_state",
    "persist_indexing_result",
    "should_skip_indexing_path",
]
