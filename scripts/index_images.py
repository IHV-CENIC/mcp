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

import sys
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parent

if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from indexer_cli_framework import (  # noqa: E402
    REPO_ROOT,
    add_collection_arg,
    add_embedding_model_arg,
    add_extensions_arg,
    add_force_reindex_arg,
    add_max_files_arg,
    add_path_arg,
    add_qdrant_url_arg,
    add_recreate_collection_arg,
    add_state_path_arg,
    add_toggle_arg_pair,
    build_parser,
    positive_int_or_none,
    print_index_summary,
)
from ihv.image_indexer import index_images  # noqa: E402


def _build_parser() -> object:
    """Build the CLI parser for the image indexing command."""
    parser = build_parser("Index images into Qdrant")
    add_path_arg(
        parser,
        "--images-dir",
        required=True,
        help_text="Directory containing images to index",
    )
    add_qdrant_url_arg(parser)
    add_collection_arg(parser, default="ihv_images")
    add_embedding_model_arg(parser, default="BAAI/bge-small-en-v1.5")
    add_state_path_arg(
        parser,
        flag="--state-path",
        default=REPO_ROOT / "data" / "image_index_state.json",
        help_text="Path to state file tracking indexed images",
    )
    add_extensions_arg(
        parser,
        default=[".jpg", ".jpeg", ".png"],
        help_text="Image file extensions to index",
    )
    add_toggle_arg_pair(
        parser,
        enabled_flag="--use-ocr",
        disabled_flag="--no-ocr",
        dest="use_ocr",
        default=True,
        enabled_help="Extract text using OCR (requires pytesseract)",
        disabled_help="Skip OCR text extraction",
    )
    parser.add_argument(
        "--use-caption",
        action="store_true",
        help="Generate image captions (requires vision model)",
    )
    add_max_files_arg(parser)
    add_force_reindex_arg(parser)
    add_recreate_collection_arg(parser)
    return parser


def main() -> int:
    """CLI entrypoint: index images into Qdrant (OCR and/or captioning)."""
    args = _build_parser().parse_args()

    result = index_images(
        images_dir=args.images_dir,
        qdrant_url=args.qdrant_url,
        collection=args.collection,
        embedding_model=args.embedding_model,
        state_path=args.state_path,
        extensions=args.extensions,
        use_ocr=args.use_ocr,
        use_caption=args.use_caption,
        max_files=positive_int_or_none(args.max_files),
        force_reindex=args.force_reindex,
        recreate_collection=args.recreate_collection,
    )

    print_index_summary(result, style="multiline", label="Indexing complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
