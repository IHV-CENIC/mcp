"""Embed chunk JSONL into Qdrant-ready point JSONL.

This CLI reads chunk records produced by the indexing pipeline, batches the
chunk text through the embedding backend, and writes JSONL point payloads that
`mcp/scripts/upsert_points.py` can send to Qdrant.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from indexer_cli_framework import ensure_mcp_src_on_path


ensure_mcp_src_on_path()


def main() -> int:
    """Embed chunk records into vectors and write Qdrant point JSONL.

    Returns:
        Process exit code for the CLI invocation.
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
