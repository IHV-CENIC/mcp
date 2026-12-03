"""Upsert embedded points into Qdrant.

Run from the repository root with ``PYTHONPATH=src:../ihv python -m ihv.upsert_points``.
It reads point records from :mod:`ihv.embed_chunks` and upserts them into a target Qdrant
collection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qdrant_client.http.models import PointStruct


def main() -> int:
    """Upsert JSONL point records into Qdrant, creating the collection when needed."""
    from ihv.jsonl_records import load_jsonl_records
    from ihv.qdrant_transport import build_qdrant_client, ensure_collection

    parser = argparse.ArgumentParser(description="Upsert JSONL points into Qdrant")
    parser.add_argument(
        "--points",
        default="data/points.jsonl",
        help="Input points JSONL (from ihv.embed_chunks)",
    )
    parser.add_argument("--collection", default="ihv_chunks")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--batch-size", type=int, default=128)

    args = parser.parse_args()

    points_path = Path(args.points)

    client = build_qdrant_client(qdrant_url=args.qdrant_url)

    raw_points = load_jsonl_records(points_path)

    if not raw_points:
        print("No points found; nothing to upsert")
        return 0

    vector_size = len(raw_points[0]["vector"])
    ensure_collection(
        client,
        collection=args.collection,
        vector_size=vector_size,
    )

    upserted = 0
    for i in range(0, len(raw_points), args.batch_size):
        batch = raw_points[i : i + args.batch_size]
        points = [
            PointStruct(
                id=p["id"],
                vector=p["vector"],
                payload=p.get("payload", {}),
            )
            for p in batch
        ]
        client.upsert(collection_name=args.collection, points=points)
        upserted += len(points)

    print(f"Upserted {upserted} points into {args.collection}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
