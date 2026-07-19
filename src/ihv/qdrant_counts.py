"""Report point counts for a Qdrant collection.

Run from the repository root with ``PYTHONPATH=mcp/src python -m ihv.qdrant_counts``.
The command reports total, child, parent, and unlabeled point counts for retrieval-index
validation.
"""

import argparse
import time

from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for collection count reporting.

    Returns:
        The populated argparse namespace for the count-report command.
    """

    parser = argparse.ArgumentParser(description="Count points in a Qdrant collection.")
    parser.add_argument("--url", default="http://127.0.0.1:6333")
    parser.add_argument("--collection", default="ihv_chunks")
    parser.add_argument("--retries", type=int, default=60)
    parser.add_argument("--sleep", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    """Report total, child, and parent point counts for a Qdrant collection.

    The command retries the initial collection lookup so it can run in startup probes while a
    local or containerized Qdrant instance finishes initialization.
    """

    args = _parse_args()

    client = QdrantClient(url=args.url, timeout=60)

    last: Exception | None = None
    info = None
    for _ in range(args.retries):
        try:
            info = client.get_collection(args.collection)
            break
        except Exception as error:  # noqa: BLE001
            last = error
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
