"""Exercise score fusion, parent deduplication, and reranking through complete search."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ihv import bm25, retrieval_search
from ihv.bm25 import BM25Doc
from ihv.retrieval_config import RetrievalConfig
from ihv.retrieval_search import HybridSearch


class Vector(list):
    """Match the embedding runtime's vector conversion."""

    def tolist(self):
        """Return a detached plain vector."""
        return list(self)


class Embedder:
    """Record query and document batches with controllable rerank outcomes."""

    def __init__(self, *, fail=False, vectors=None):
        self.calls = []
        self.fail = fail
        self.vectors = vectors or [[1, 0]]

    def embed(self, texts):
        """Embed the query first, then supply the configured document vectors."""
        self.calls.append(texts)
        if len(self.calls) == 1:
            return [Vector([1, 0])]
        if self.fail:
            raise RuntimeError("rerank failed")
        return [Vector(value) for value in self.vectors]


class Qdrant:
    """Supply dense results in retained order and record the clamped limit."""

    def __init__(self, points):
        self.points = points
        self.calls = []

    def query_points(self, **kwargs):
        """Return dense candidates without truncating their configured test window."""
        self.calls.append(kwargs)
        return SimpleNamespace(points=self.points)


class KeywordIndex:
    """Supply fixed BM25 results and record keyword window sizing."""

    def __init__(self, matches):
        self.matches = matches
        self.calls = []

    def search(self, query, *, limit):
        """Return configured documents and raw scores in source order."""
        self.calls.append((query, limit))
        return self.matches


def point(name, score, *, parent=None, text=None):
    """Build a dense payload with the real retrieval field names."""
    return SimpleNamespace(
        id=name,
        score=score,
        payload={
            "title": name,
            "source_path": "docs/" + name,
            "text": name if text is None else text,
            "parent_chunk_id": parent,
        },
    )


def search(points, *, keyword=(), embedder=None, **settings):
    """Construct complete search with isolated dense, keyword, and embedding adapters."""
    return HybridSearch(
        Qdrant(points),
        embedder or Embedder(),
        RetrievalConfig(collection="test", **settings),
        bm25_index=KeywordIndex(keyword),
        bm25_built_at=float("inf"),
    )


def ids(results):
    """Read final identifiers while checking the complete public result shape."""
    assert all(set(result) == {"id", "title", "url"} for result in results)
    return [result["id"] for result in results]


@pytest.mark.parametrize("scores", [[], [2], [2, 4], [3, 3], [0, 0, 0], [-2, -1, -3]])
def test_dense_normalization_and_stable_ties(scores):
    """Normalize dense scores and retain source order for equal scores."""
    names = [str(i) for i in range(len(scores))]
    owner = search(
        [point(name, score) for name, score in zip(names, scores)], hybrid_enabled=False
    )
    expected = sorted(names, key=lambda name: scores[int(name)], reverse=True)
    assert ids(owner.search_results("query", 50)) == expected


def test_fusion_precedes_parent_dedupe_and_respects_keyword_window():
    """Keep the best fused child per parent after both source orders contribute."""
    points = [
        point("a", 0.8, parent="p"),
        point("s", 0.4),
        point("lower", 0.1, parent="p"),
    ]
    keyword = [
        (BM25Doc(name, name, "docs/" + name, name), score)
        for name, score in [("s", 0.9), ("lower", 0.3), ("a", 0.2)]
    ]
    owner = search(points, keyword=keyword, keyword_weight=0.5)
    assert ids(owner.search_results("query", 10)) == ["s", "a"]
    assert owner.bm25_index.calls == [("query", 30)]
    owner.config = replace(owner.config, hierarchical_enabled=False)
    assert ids(owner.search_results("query", 10)) == ["s", "a", "lower"]


@pytest.mark.parametrize(
    "fail,vectors",
    [
        (False, [[0, 1], [1, 0], [1, 1]]),
        (True, [[1, 0]]),
        (False, [[1, 0]]),
        (False, [[0, 0], [0, 0], [0, 0]]),
    ],
)
def test_rerank_window_and_failure_order(fail, vectors):
    """Rerank only the selected window and retain fused order on any rerank failure."""
    embedder = Embedder(fail=fail, vectors=vectors)
    owner = search(
        [
            point(name, score)
            for name, score in [
                ("bad", 0.9),
                ("good", 0.8),
                ("middle", 0.7),
                ("outside", 0.6),
            ]
        ],
        embedder=embedder,
        hybrid_enabled=False,
        rerank_enabled=True,
        rerank_top_n_default=2,
        rerank_text_chars=100,
    )
    expected = "good" if not fail and vectors == [[0, 1], [1, 0], [1, 1]] else "bad"
    assert ids(owner.search_results("query", 1)) == [expected]
    assert embedder.calls == [["query"], ["bad", "good", "middle"]]


@pytest.mark.parametrize("chars", [-1, 0, 2])
def test_rerank_text_limit_and_parent_dedupe_precede_embedding(chars):
    """Exclude duplicate parents before truncating the selected document texts."""
    embedder = Embedder(vectors=[[1, 0], [0, 1]])
    owner = search(
        [point("a", 3, parent="p"), point("b", 2, parent="p"), point("c", 1)],
        embedder=embedder,
        hybrid_enabled=False,
        rerank_enabled=True,
        rerank_text_chars=chars,
    )
    assert ids(owner.search_results("query", 2)) == ["a", "c"]
    assert embedder.calls == [["query"], ["a"[: max(0, chars)], "c"[: max(0, chars)]]]


def test_score_policy_is_private_to_complete_search():
    """Keep the index interface and complete search while retiring the ranking stage."""
    assert bm25.__all__ == ["BM25Doc", "BM25Index"]
    assert not hasattr(bm25, "minmax_normalize")
    assert not hasattr(bm25, "tokenize")
    assert retrieval_search.__all__ == ["HybridSearch"]
    assert not Path("src/ihv/retrieval_ranking.py").exists()
