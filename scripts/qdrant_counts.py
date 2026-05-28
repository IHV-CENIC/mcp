#!/usr/bin/env python3

"""CLI: report point counts for a Qdrant collection.

This helper is useful for quickly checking index size and (when applicable)
child/parent chunk distributions.
"""

import argparse
import time

from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue


def _parse_args() -> argparse.Namespace:
    """Parse CLI args for collection count reporting.

    Returns:
        The populated argparse namespace for the count-report command.
    """

    p = argparse.ArgumentParser(description="Count points in a Qdrant collection.")
    p.add_argument("--url", default="http://127.0.0.1:6333")
    p.add_argument("--collection", default="ihv_chunks")
    p.add_argument("--retries", type=int, default=60)
    p.add_argument("--sleep", type=float, default=0.25)
    return p.parse_args()


def main() -> None:
    """Report total, child, and parent point counts for a Qdrant collection.

    The helper retries the initial collection lookup so it can be used in startup probes while
    a local or containerized Qdrant instance is still finishing initialization.
    """

    args = _parse_args()

    client = QdrantClient(url=args.url, timeout=60)

    last: Exception | None = None
    info = None
    for _ in range(args.retries):
        try:
            info = client.get_collection(args.collection)
            break
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(args.sleep)

    if info is None:
        assert last is not None
        raise last

    child = client.count(
        collection_name=args.collection,
        count_filter=Filter(
            must=[
                FieldCondition(
                    key="chunk_level",
                    match=MatchValue(value="child"),
                )
            ]
        ),
        exact=True,
    ).count

    parent = client.count(
        collection_name=args.collection,
        count_filter=Filter(
            must=[
                FieldCondition(
                    key="chunk_level",
                    match=MatchValue(value="parent"),
                )
            ]
        ),
        exact=True,
    ).count

    total = info.points_count
    if total is None:
        total = client.count(collection_name=args.collection, exact=True).count

    print("collection_points_count", total)
    print("child_chunks", child)
    print("parent_chunks", parent)
    print("unlabeled_chunks", total - child - parent)


if __name__ == "__main__":
    main()
