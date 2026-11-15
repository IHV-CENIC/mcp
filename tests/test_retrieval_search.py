"""Regression tests for direct MCP hybrid-search and fetch ownership."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ihv.retrieval_config import RetrievalConfig
from ihv.retrieval_fetch import fetch_retrieval_result
from ihv.retrieval_search import HybridSearch


REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeVector(list[float]):
    """Small vector object matching the embedder ``tolist`` contract."""

    def tolist(self) -> list[float]:
        """Return a plain vector list."""
        return list(self)


class FakeEmbedder:
    """Embed text into a stable dummy vector."""

    def embed(self, texts: list[str]) -> list[FakeVector]:
        """Return one dummy vector per input text."""
        return [FakeVector([1.0, 0.0]) for _ in texts]


@dataclass
class FakePoint:
    """Minimal Qdrant point shape consumed by retrieval search."""

    id: str
    payload: dict[str, Any]
    score: float


@dataclass
class FakeQueryResponse:
    """Minimal Qdrant query response shape consumed by retrieval search."""

    points: list[FakePoint]


class RecordingQdrant:
    """Record query calls and return a fixed response."""

    def __init__(self, response: FakeQueryResponse | None = None) -> None:
        self.response = response or FakeQueryResponse(points=[])
        self.query_calls: list[dict[str, Any]] = []

    def query_points(self, **kwargs: Any) -> FakeQueryResponse:
        """Record one vector search request."""
        self.query_calls.append(kwargs)
        return self.response


class FailingQdrant(RecordingQdrant):
    """Qdrant fake that fails every vector search request."""

    def query_points(self, **kwargs: Any) -> FakeQueryResponse:
        """Record the request before raising the configured failure."""
        self.query_calls.append(kwargs)
        raise RuntimeError("query failed")


class FetchingQdrant:
    """Record fetch requests and return points by requested identifier."""

    def __init__(
        self,
        points_by_id: dict[str, list[FakePoint]],
        *,
        fails: bool = False,
    ) -> None:
        self.points_by_id = points_by_id
        self.fails = fails
        self.retrieve_calls: list[dict[str, Any]] = []

    def retrieve(self, **kwargs: Any) -> list[FakePoint]:
        """Record one payload retrieval or raise the configured failure."""
        self.retrieve_calls.append(kwargs)
        if self.fails:
            raise RuntimeError("retrieve failed")
        return self.points_by_id.get(str(kwargs["ids"][0]), [])


def build_config(
    *,
    allowed_path_prefixes: tuple[str, ...] = (),
) -> RetrievalConfig:
    """Build shared settings that avoid BM25 side effects in focused tests."""
    return RetrievalConfig(
        collection="test_chunks",
        hybrid_enabled=False,
        allowed_path_prefixes=allowed_path_prefixes,
    )


def build_search(
    qdrant: Any,
    *,
    allowed_path_prefixes: tuple[str, ...] = (),
) -> HybridSearch:
    """Build the direct cached search owner with focused-test settings."""
    return HybridSearch(
        qdrant=qdrant,
        embedder=FakeEmbedder(),
        config=build_config(
            allowed_path_prefixes=allowed_path_prefixes,
        ),
    )


def test_search_uses_child_filter_without_unfiltered_retry() -> None:
    """Query Qdrant once with the configured child filter."""
    qdrant = RecordingQdrant(
        FakeQueryResponse(
            points=[
                FakePoint(
                    id="chunk-1",
                    payload={
                        "title": "Sensor Notes",
                        "source_path": "docs/sensors.md",
                        "text": "soil sensor notes",
                    },
                    score=0.8,
                )
            ]
        )
    )

    results = build_search(qdrant).search_results("soil", top_k=3)

    assert results == [{"id": "chunk-1", "title": "Sensor Notes", "url": "docs/sensors.md"}]
    assert len(qdrant.query_calls) == 1
    assert qdrant.query_calls[0]["collection_name"] == "test_chunks"
    assert qdrant.query_calls[0]["limit"] == 3
    assert qdrant.query_calls[0]["with_payload"] is True
    assert qdrant.query_calls[0]["query_filter"] is not None


def test_search_failure_returns_empty_results_without_unfiltered_retry() -> None:
    """A filtered query failure should not trigger a broader unfiltered search."""
    qdrant = FailingQdrant()

    assert build_search(qdrant).search_results("soil", top_k=3) == []
    assert len(qdrant.query_calls) == 1
    assert qdrant.query_calls[0]["query_filter"] is not None


def test_fetch_promotes_child_payload_to_its_parent() -> None:
    """A hierarchical child fetch should return the available parent payload."""
    qdrant = FetchingQdrant(
        {
            "child-1": [
                FakePoint(
                    id="child-1",
                    payload={
                        "chunk_level": "child",
                        "parent_chunk_id": "parent-1",
                        "source_path": "docs/child.md",
                        "text": "child text",
                    },
                    score=0.0,
                )
            ],
            "parent-1": [
                FakePoint(
                    id="parent-1",
                    payload={
                        "title": "Parent Notes",
                        "source_path": "docs/parent.md",
                        "page_start": 3,
                        "page_end": 4,
                        "text": "parent text",
                    },
                    score=0.0,
                )
            ],
        }
    )

    result = fetch_retrieval_result(
        qdrant,
        " child-1 ",
        config=build_config(),
    )

    assert result == {
        "id": "parent-1",
        "title": "Parent Notes",
        "url": "docs/parent.md",
        "metadata": {
            "source_path": "docs/parent.md",
            "page_start": 3,
            "page_end": 4,
        },
        "text": "parent text",
    }
    assert [call["ids"] for call in qdrant.retrieve_calls] == [
        ["child-1"],
        ["parent-1"],
    ]


def test_fetch_rejects_out_of_scope_payload() -> None:
    """Fetch should not expose a payload outside the configured source prefixes."""
    qdrant = FetchingQdrant(
        {
            "chunk-1": [
                FakePoint(
                    id="chunk-1",
                    payload={
                        "source_path": "private/notes.md",
                        "text": "restricted text",
                    },
                    score=0.0,
                )
            ]
        }
    )

    result = fetch_retrieval_result(
        qdrant,
        "chunk-1",
        config=build_config(allowed_path_prefixes=("docs/",)),
    )

    assert result is None
    assert [call["ids"] for call in qdrant.retrieve_calls] == [["chunk-1"]]


def test_fetch_failure_returns_none() -> None:
    """A Qdrant retrieval failure should preserve the existing missing-result contract."""
    qdrant = FetchingQdrant({}, fails=True)

    assert fetch_retrieval_result(qdrant, "chunk-1", config=build_config()) is None
    assert [call["ids"] for call in qdrant.retrieve_calls] == [["chunk-1"]]


def test_server_composes_direct_search_and_fetch_owners_without_facade() -> None:
    """Keep retired aggregation modules and moved contracts out of orchestration."""
    runtime_path = REPO_ROOT / "src/ihv/retrieval_runtime.py"
    support_path = REPO_ROOT / "src/ihv/retrieval_support.py"
    server_source = (REPO_ROOT / "src/ihv/mcp_server.py").read_text(encoding="utf-8")
    candidate_source = (REPO_ROOT / "src/ihv/retrieval_candidates.py").read_text(
        encoding="utf-8"
    )
    search_source = (REPO_ROOT / "src/ihv/retrieval_search.py").read_text(encoding="utf-8")
    fetch_source = (REPO_ROOT / "src/ihv/retrieval_fetch.py").read_text(encoding="utf-8")

    assert not runtime_path.exists()
    assert not support_path.exists()
    assert "from ihv.retrieval_search import HybridSearch" in server_source
    assert "from ihv.retrieval_fetch import fetch_retrieval_result" in server_source
    assert "HybridSearch(" in server_source
    assert "def query_dense_candidates(" in candidate_source
    assert "def merge_keyword_candidates(" in candidate_source
    assert "def query_dense_candidates(" not in search_source
    assert "def merge_keyword_candidates(" not in search_source
    assert "class DenseSearchResult" not in search_source
    assert "def fetch_retrieval_result(" not in search_source
    assert "def fetch_retrieval_result(" in fetch_source
