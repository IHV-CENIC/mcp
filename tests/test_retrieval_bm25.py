"""Focused tests for MCP BM25 cache refresh behavior."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ihv import retrieval_bm25
from ihv.bm25 import BM25Doc, BM25Index
from ihv.retrieval_bm25 import refresh_bm25_index


@dataclass
class FakePoint:
    """Minimal Qdrant point shape consumed by the refresh helper."""

    id: str
    payload: dict[str, Any]


class RecordingQdrant:
    """Return one scroll page and record the requested collection/filter."""

    def __init__(self, pages: list[tuple[list[FakePoint], object | None]]) -> None:
        self.pages = iter(pages)
        self.scroll_calls: list[dict[str, Any]] = []

    def scroll(self, **kwargs: Any) -> tuple[list[FakePoint], object | None]:
        """Record one scroll call and return its configured page."""

        self.scroll_calls.append(kwargs)
        return next(self.pages)


def test_refresh_bm25_index_builds_from_qdrant_payload_text() -> None:
    """Successful scrolls produce a searchable index and report a refresh."""

    qdrant = RecordingQdrant(
        [
            (
                [
                    FakePoint(
                        id="chunk-1",
                        payload={
                            "title": "Soil notes",
                            "source_path": "docs/soil.md",
                            "text": "soil moisture notes",
                        },
                    ),
                    FakePoint(id="missing-text", payload={"title": "Skip me"}),
                ],
                None,
            )
        ]
    )

    result = refresh_bm25_index(
        qdrant,
        collection="chunks",
        hierarchical_enabled=True,
        hierarchical_use_child_filter=True,
        fallback=None,
    )

    assert result.refreshed is True
    assert result.index is not None
    assert [doc.id for doc, _score in result.index.search("soil")] == ["chunk-1"]
    assert qdrant.scroll_calls[0]["collection_name"] == "chunks"
    assert qdrant.scroll_calls[0]["scroll_filter"] is not None


def test_bm25_refresh_owner_exposes_only_refresh_contracts() -> None:
    """Keep stored-payload conversion private to the BM25 refresh owner."""
    assert retrieval_bm25.__all__ == ["BM25RefreshResult", "refresh_bm25_index"]
    assert not hasattr(retrieval_bm25, "build_bm25_doc_from_payload")


def test_refresh_bm25_index_reuses_fallback_when_scroll_fails() -> None:
    """Failed refreshes preserve the previous cache and do not report success."""

    fallback = BM25Index([BM25Doc("chunk-1", "Soil notes", "docs/soil.md", "soil")])

    class FailingQdrant:
        def scroll(self, **_kwargs: Any) -> None:
            """Raise the simulated Qdrant refresh failure."""

            raise RuntimeError("scroll failed")

    result = refresh_bm25_index(
        FailingQdrant(),
        collection="chunks",
        hierarchical_enabled=False,
        hierarchical_use_child_filter=False,
        fallback=fallback,
    )

    assert result.refreshed is False
    assert result.index is fallback
