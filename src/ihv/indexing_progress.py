"""Persist incremental indexer progress and validate per-path results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ihv.indexing_results import IndexingPathResult
from ihv.indexing_state import save_state


def can_reuse_indexed_path(
    previous: object, *, mtime_iso: str, config_changed: bool, force_reindex: bool
) -> bool:
    """Check whether the saved result matches the current file and index config."""
    return (
        not force_reindex
        and not config_changed
        and isinstance(previous, dict)
        and previous.get("mtime") == mtime_iso
        and not previous.get("error")
    )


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

    def should_skip(
        self,
        *,
        source_path: str,
        mtime_iso: str,
        force_reindex: bool,
    ) -> bool:
        """Check whether this run can reuse an unchanged, error-free source.

        Args:
            source_path: Source identity stored in document progress.
            mtime_iso: Current modification time in normalized UTC form.
            force_reindex: Whether the caller requires all paths to be processed.

        Returns:
            Whether matching progress can be reused with the current configuration.
        """
        return can_reuse_indexed_path(
            self.docs.get(source_path),
            mtime_iso=mtime_iso,
            config_changed=self.config_changed,
            force_reindex=force_reindex,
        )

    def record_result(
        self,
        *,
        source_path: str,
        mtime_iso: str,
        result: IndexingPathResult,
    ) -> None:
        """Validate one result and persist its document progress immediately.

        Extra fields can replace standard fields. An explicit result error takes
        precedence over an extra error field. Update the existing document mapping
        before saving the complete run state.

        Args:
            source_path: Source identity associated with the result.
            mtime_iso: Current modification time in normalized UTC form.
            result: Processed, skipped, or failed result to persist.

        Raises:
            ValueError: If a failed result has an error value of None.
        """
        if result.status == "failed" and result.error is None:
            raise ValueError("failed indexing results require an error message")
        doc_state: dict[str, object] = {
            "mtime": mtime_iso,
            "doc_id": result.doc_id,
            "chunks": result.chunks,
        }
        if result.extra_fields:
            doc_state.update(result.extra_fields)
        if result.error is not None:
            doc_state["error"] = result.error

        self.docs[source_path] = doc_state
        save_state(self.state_path, self.state)


__all__ = ["IndexingRunContext", "can_reuse_indexed_path"]
