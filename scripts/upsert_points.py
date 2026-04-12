"""CLI: upsert embedded points into Qdrant.

Reads point records produced by `mcp/scripts/embed_chunks.py` and upserts them into
a target Qdrant collection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from qdrant_client.http.models import PointStruct

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "mcp" / "src"))


def main() -> int:
    """Upsert JSONL point records into Qdrant (creating the collection if needed)."""
    # Import after the repo-local path bootstrap so this script still runs directly.
    from ihv.qdrant_helpers import build_qdrant_client, ensure_collection

    parser = argparse.ArgumentParser(description="Upsert JSONL points into Qdrant")
    parser.add_argument(
        "--points",
        default="data/points.jsonl",
        help="Input points JSONL (from mcp/scripts/embed_chunks.py)",
    )
    parser.add_argument("--collection", default="ihv_chunks")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--batch-size", type=int, default=128)

    args = parser.parse_args()

    points_path = Path(args.points)

    client = build_qdrant_client(qdrant_url=args.qdrant_url)

    raw_points: list[dict] = []
    with points_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw_points.append(json.loads(line))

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
