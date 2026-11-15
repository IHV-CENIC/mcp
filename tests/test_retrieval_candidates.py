"""Regression tests for direct dense and keyword retrieval candidate collection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from ihv import retrieval_candidates as candidate_owner
from ihv.bm25 import BM25Doc, BM25Index
from ihv.retrieval_candidates import (
    build_search_candidate,
    merge_keyword_candidates,
    query_dense_candidates,
)
from ihv.retrieval_config import RetrievalConfig


class FakeVector(list[float]):
    """Provide the vector ``tolist`` contract used by embedding runtimes."""

    def tolist(self) -> list[float]:
        """Return the vector as a plain list."""

        return list(self)


class RecordingEmbedder:
    """Record query text and return one stable dense vector."""

    def __init__(self, *, fails: bool = False) -> None:
        self.fails = fails
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[FakeVector]:
        """Return a vector or raise the configured embedding failure."""

        self.calls.append(texts)
        if self.fails:
            raise RuntimeError("embedding failed")
        return [FakeVector([1.0, 0.0])]


@dataclass
class FakePoint:
    """Provide the Qdrant point fields consumed by candidate collection."""

    id: str
    payload: dict[str, Any]
    score: float


@dataclass
class FakeQueryResponse:
    """Provide the Qdrant query response shape consumed by candidate collection."""

    points: list[FakePoint]


class RecordingQdrant:
    """Record dense queries and return or reject one fixed response."""

    def __init__(self, response: FakeQueryResponse, *, fails: bool = False) -> None:
        self.response = response
        self.fails = fails
        self.query_calls: list[dict[str, Any]] = []

    def query_points(self, **kwargs: Any) -> FakeQueryResponse:
        """Record one dense query and return or raise the configured result."""

        self.query_calls.append(kwargs)
        if self.fails:
            raise RuntimeError("query failed")
        return self.response


class RecordingKeywordIndex(BM25Index):
    """Return fixed BM25 matches while recording the expanded candidate window."""

    def __init__(self, matches: list[tuple[BM25Doc, float]]) -> None:
        super().__init__([])
        self.matches = matches
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, *, limit: int = 20) -> list[tuple[BM25Doc, float]]:
        """Return fixed matches for one recorded query."""

        self.calls.append((query, limit))
        return self.matches


def test_candidate_owner_exposes_only_collection_contracts() -> None:
    """Candidate collection has one exact direct-owner surface."""

    assert candidate_owner.__all__ == [
        "DenseSearchResult",
        "RetrievalSearchCandidate",
        "build_search_candidate",
        "merge_keyword_candidates",
        "query_dense_candidates",
    ]


def test_dense_collection_filters_paths_and_preserves_aligned_scores() -> None:
    """Dense collection keeps accepted Qdrant payloads and scores in response order."""

    qdrant = RecordingQdrant(
        FakeQueryResponse(
            points=[
                FakePoint(
                    id="allowed",
                    payload={
                        "title": "Allowed notes",
                        "source_path": "docs/allowed.md",
                        "text": "soil notes",
                        "parent_chunk_id": "parent-1",
                    },
                    score=0.8,
                ),
                FakePoint(
                    id="private",
                    payload={
                        "source_path": "private/notes.md",
                        "text": "private notes",
                    },
                    score=0.7,
                ),
            ]
        )
    )
    embedder = RecordingEmbedder()
    config = RetrievalConfig(collection="chunks", allowed_path_prefixes=("docs/",))

    result = query_dense_candidates(
        qdrant,
        embedder,
        config,
        query_text="soil",
        limit=4,
    )

    assert result is not None
    assert result.query_vector == [1.0, 0.0]
    assert result.candidate_ids == ["allowed"]
    assert result.candidate_scores == [0.8]
    assert result.candidates["allowed"] == build_search_candidate(
        chunk_id="allowed",
        title="Allowed notes",
        source_path="docs/allowed.md",
        text="soil notes",
        vec_score=0.8,
        parent_id="parent-1",
    )
    assert embedder.calls == [["soil"]]
    assert len(qdrant.query_calls) == 1
    assert qdrant.query_calls[0]["collection_name"] == "chunks"
    assert qdrant.query_calls[0]["query"] == [1.0, 0.0]
    assert qdrant.query_calls[0]["limit"] == 4
    assert qdrant.query_calls[0]["with_payload"] is True
    assert qdrant.query_calls[0]["query_filter"] is not None


def test_dense_collection_contains_qdrant_failures_but_not_embedding_failures() -> None:
    """Qdrant rejection is a missing result while embedding failures remain caller-visible."""

    config = RetrievalConfig(collection="chunks")
    qdrant = RecordingQdrant(FakeQueryResponse(points=[]), fails=True)

    assert (
        query_dense_candidates(
            qdrant,
            RecordingEmbedder(),
            config,
            query_text="soil",
            limit=3,
        )
        is None
    )
    with pytest.raises(RuntimeError, match="embedding failed"):
        query_dense_candidates(
            RecordingQdrant(FakeQueryResponse(points=[])),
            RecordingEmbedder(fails=True),
            config,
            query_text="soil",
            limit=3,
        )


def test_keyword_collection_merges_existing_and_new_in_scope_matches() -> None:
    """Keyword collection updates dense matches and adds only allowed BM25 documents."""

    existing = build_search_candidate(
        chunk_id="existing",
        title="Dense notes",
        source_path="docs/dense.md",
        text="dense text",
        vec_score=0.8,
    )
    candidate_map = {"existing": existing}
    index = RecordingKeywordIndex(
        [
            (BM25Doc("existing", "Dense notes", "docs/dense.md", "dense text"), 2.0),
            (BM25Doc("new", "New notes", "docs/new.md", "keyword text"), 1.5),
            (BM25Doc("private", "Private", "private/notes.md", "private text"), 1.0),
        ]
    )

    ids, scores = merge_keyword_candidates(
        index,
        candidate_map,
        query_text="soil",
        limit=2,
        allowed_path_prefixes=("docs/",),
    )

    assert ids == ["existing", "new"]
    assert scores == [2.0, 1.5]
    assert index.calls == [("soil", 6)]
    assert candidate_map["existing"]["kw_score"] == 2.0
    assert candidate_map["new"] == build_search_candidate(
        chunk_id="new",
        title="New notes",
        source_path="docs/new.md",
        text="keyword text",
        kw_score=1.5,
    )
    assert "private" not in candidate_map


def test_keyword_collection_without_index_is_an_exact_noop() -> None:
    """Disabled or unavailable BM25 search leaves the candidate inventory unchanged."""

    candidate_map = {
        "dense": build_search_candidate(
            chunk_id="dense",
            title="Dense",
            source_path="docs/dense.md",
            text="dense text",
        )
    }
    original = candidate_map.copy()

    assert merge_keyword_candidates(
        None,
        candidate_map,
        query_text="soil",
        limit=2,
        allowed_path_prefixes=(),
    ) == ([], [])
    assert candidate_map == original
