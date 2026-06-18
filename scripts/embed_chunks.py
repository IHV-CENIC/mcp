"""Embed chunk JSONL into Qdrant-ready point JSONL.

This CLI reads chunk records produced by the paper indexing pipeline, batches the chunk text
through the embedding backend, and writes JSONL point records that
``mcp/scripts/upsert_points.py`` can send to Qdrant. Payload defaults are delegated to
``ihv.qdrant_payloads`` so point-file generation stays aligned with direct indexer upserts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mcp_script_bootstrap import ensure_mcp_src_on_path


ensure_mcp_src_on_path()

from ihv.jsonl_records import load_jsonl_records  # noqa: E402
from ihv.qdrant_payloads import ChunkPayloadRequest, build_chunk_payload  # noqa: E402


def main() -> int:
    """Embed chunk records into vectors and write Qdrant point JSONL.

    The command reads ``--chunks`` as newline-delimited chunk dictionaries, skips blank lines,
    embeds text in ``--batch-size`` groups, and writes one point dictionary per embedded chunk
    to ``--out``.

    Returns:
        Zero after all input records are embedded and written.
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

    records = load_jsonl_records(chunks_path)

    count = 0
    with out_path.open("w", encoding="utf-8") as out:
        for i in range(0, len(records), args.batch_size):
            batch = records[i : i + args.batch_size]
            texts = [r["text"] for r in batch]
            vectors = embed_texts(texts, model_name=args.model)

            for record, vector in zip(batch, vectors, strict=True):
                chunk_id = record["chunk_id"]
                point = {
                    "id": chunk_id,
                    "vector": vector,
                    "payload": build_chunk_payload(
                        ChunkPayloadRequest(chunk=record, doc_type="paper")
                    ),
                }
                out.write(json.dumps(point, ensure_ascii=False) + "\n")
                count += 1

    print(f"Embedded {count} chunks -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
