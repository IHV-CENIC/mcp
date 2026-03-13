#!/usr/bin/env python3
"""
Index image files into Qdrant for RAG search.

Extracts text from images via OCR and optionally generates captions.

Usage:
    python mcp/scripts/index_images.py \\
        --images-dir /path/to/images \\
        --qdrant-url http://localhost:6333 \\
        --collection ihv_images \\
        --state-path data/image_index_state.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "mcp" / "src"))

from ihv.image_indexer import index_images  # noqa: E402


def main() -> None:
    """CLI entrypoint: index images into Qdrant (OCR and/or captioning)."""
    parser = argparse.ArgumentParser(description="Index images into Qdrant")
    parser.add_argument(
        "--images-dir",
        type=Path,
        required=True,
        help="Directory containing images to index",
    )
    parser.add_argument(
        "--qdrant-url",
        type=str,
        default="http://localhost:6333",
        help="Qdrant server URL",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default="ihv_images",
        help="Qdrant collection name",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="BAAI/bge-small-en-v1.5",
        help="Embedding model name",
    )
    parser.add_argument(
        "--state-path",
        type=Path,
        default=REPO_ROOT / "data" / "image_index_state.json",
        help="Path to state file tracking indexed images",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        nargs="+",
        default=[".jpg", ".jpeg", ".png"],
        help="Image file extensions to index",
    )
    parser.add_argument(
        "--use-ocr",
        action="store_true",
        default=True,
        help="Extract text using OCR (requires pytesseract)",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_false",
        dest="use_ocr",
        help="Skip OCR text extraction",
    )
    parser.add_argument(
        "--use-caption",
        action="store_true",
        help="Generate image captions (requires vision model)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        help="Maximum number of files to index (for testing)",
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Force reindex of all files regardless of modification time",
    )
    parser.add_argument(
        "--recreate-collection",
        action="store_true",
        help="Delete and recreate the Qdrant collection",
    )

    args = parser.parse_args()

    result = index_images(
        images_dir=args.images_dir,
        qdrant_url=args.qdrant_url,
        collection=args.collection,
        embedding_model=args.embedding_model,
        state_path=args.state_path,
        extensions=args.extensions,
        use_ocr=args.use_ocr,
        use_caption=args.use_caption,
        max_files=args.max_files,
        force_reindex=args.force_reindex,
        recreate_collection=args.recreate_collection,
    )

    print("\nIndexing complete:")
    print(f"  Processed: {result['processed']}")
    print(f"  Skipped: {result['skipped']}")
    print(f"  Failed: {result['failed']}")
    print(f"  State: {result['state_path']}")
    print(f"  Collection: {result['collection']}")


if __name__ == "__main__":
    main()
