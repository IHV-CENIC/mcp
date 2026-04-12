"""CLI: embed chunk JSONL into Qdrant-ready point JSONL.

This script reads chunk records (typically produced by `mcp/scripts/chunk_pages.py`),
embeds the chunk text, and writes point records suitable for upsert.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "mcp" / "src"))


def main() -> int:
    """Embed chunk records into vectors and write Qdrant point JSONL.

    Reads JSONL chunks (from mcp/scripts/chunk_pages.py), calls the embedding backend, and
    writes JSONL points compatible with mcp/scripts/upsert_points.py.
    """
    from ihv.embeddings import embed_texts

    parser = argparse.ArgumentParser(
        description="Embed chunk records into vectors (JSONL -> JSONL points)."
    )
    parser.add_argument(
        "--chunks",
        default="data/chunks.jsonl",
        help="Input chunks JSONL (from mcp/scripts/chunk_pages.py)",
    )
    parser.add_argument(
        "--out",
        default="data/points.jsonl",
        help="Output points JSONL (one record per Qdrant point)",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model", default="BAAI/bge-base-en-v1.5")

    args = parser.parse_args()

    chunks_path = Path(args.chunks)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            records.append(json.loads(line))

    count = 0
    with out_path.open("w", encoding="utf-8") as out:
        for i in range(0, len(records), args.batch_size):
            batch = records[i : i + args.batch_size]
            texts = [r["text"] for r in batch]
            vectors = embed_texts(texts, model_name=args.model)

            for record, vector in zip(batch, vectors, strict=True):
                chunk_id = record["chunk_id"]
                payload = dict(record)
                payload.pop("chunk_id", None)
                payload.setdefault("doc_type", "paper")
                payload.setdefault("path", payload.get("source_path", ""))

                point = {"id": chunk_id, "vector": vector, "payload": payload}
                out.write(json.dumps(point, ensure_ascii=False) + "\n")
                count += 1

    print(f"Embedded {count} chunks -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
