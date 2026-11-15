"""Regression coverage for Qdrant sizing query order and CLI report values."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from ihv import qdrant_counts


@pytest.mark.parametrize("reported_total", [10, None], ids=["metadata-total", "exact-total"])
def test_counts_preserve_filters_retry_order_and_report(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reported_total: int | None,
) -> None:
    """Count child then parent chunks and fetch an exact total only when metadata lacks it."""

    calls: list[tuple[object, ...]] = []
    attempts = 0

    def get_collection(collection: str) -> SimpleNamespace:
        """Fail the first lookup to exercise startup retry behavior."""

        nonlocal attempts
        calls.append(("collection", collection))
        attempts += 1
        if attempts == 1:
            raise RuntimeError("starting")
        return SimpleNamespace(points_count=reported_total)

    def count(**kwargs: Any) -> SimpleNamespace:
        """Record the exact wire-filter model supplied to the client."""

        count_filter = kwargs.get("count_filter")
        if count_filter is None:
            level = None
        else:
            assert count_filter.should is None
            assert count_filter.must_not is None
            assert len(count_filter.must) == 1
            condition = count_filter.must[0]
            assert condition.key == "chunk_level"
            level = condition.match.value
        calls.append(("count", kwargs["collection_name"], kwargs["exact"], level))
        return SimpleNamespace(count={"child": 4, "parent": 3, None: 10}[level])

    def client(**kwargs: Any) -> SimpleNamespace:
        """Record the connection settings without connecting to Qdrant."""

        calls.append(("client", kwargs["url"], kwargs["timeout"]))
        return SimpleNamespace(get_collection=get_collection, count=count)

    monkeypatch.setattr(qdrant_counts, "QdrantClient", client)
    monkeypatch.setattr(
        qdrant_counts.time, "sleep", lambda seconds: calls.append(("sleep", seconds))
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "qdrant_counts",
            "--url",
            "http://qdrant.test:6333",
            "--collection",
            "review",
            "--retries",
            "2",
            "--sleep",
            "0.125",
        ],
    )

    qdrant_counts.main()

    expected_calls: list[tuple[object, ...]] = [
        ("client", "http://qdrant.test:6333", 60),
        ("collection", "review"),
        ("sleep", 0.125),
        ("collection", "review"),
        ("count", "review", True, "child"),
        ("count", "review", True, "parent"),
    ]
    if reported_total is None:
        expected_calls.append(("count", "review", True, None))
    assert calls == expected_calls
    assert capsys.readouterr().out == (
        "collection_points_count 10\nchild_chunks 4\nparent_chunks 3\nunlabeled_chunks 3\n"
    )
