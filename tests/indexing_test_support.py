"""Shared recording helpers for typed indexing pipeline tests."""

from __future__ import annotations

from collections.abc import MutableMapping
from pathlib import Path

from ihv import indexing_results
from ihv.indexing_progress import IndexingRunContext


class RecordingIndexingPathProcessor:
    """Return one processed result while retaining exact path-processing inputs.

    Attributes:
        calls: Shared orchestration mapping that receives the latest ``process`` call.
    """

    def __init__(self, calls: MutableMapping[str, object]) -> None:
        """Bind the processor to one test's orchestration mapping.

        Args:
            calls: Mutable mapping shared with the test's other recording collaborators.
        """

        self.calls = calls

    def __call__(
        self,
        context: IndexingRunContext,
        path: Path,
        source: str,
        mtime_iso: str,
    ) -> indexing_results.IndexingPathResult:
        """Record one path-processing call and return the standard successful result.

        Args:
            context: Initialized indexing run context.
            path: Local artifact path being processed.
            source: Stable source identity stored with the artifact.
            mtime_iso: Source modification time in ISO format.

        Returns:
            Processed result for document ``doc-1`` with one chunk.
        """

        self.calls["process"] = (context, path, source, mtime_iso)
        return indexing_results.IndexingPathResult(
            status="processed",
            doc_id="doc-1",
            chunks=1,
        )


__all__ = ["RecordingIndexingPathProcessor"]
