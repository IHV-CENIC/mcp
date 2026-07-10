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
from collections.abc import Sequence
from typing import Any

from mcp_script_bootstrap import REPO_ROOT, ensure_mcp_src_on_path

ensure_mcp_src_on_path()

from ihv.image_indexer import index_images  # noqa: E402
from ihv.indexer_cli_parser import (  # noqa: E402
    IndexerCommandParserSpec,
    build_indexer_command_parser,
)
from ihv.indexer_cli_arguments import (  # noqa: E402
    add_toggle_arg_pair,
    positive_int_or_none,
)
from ihv.indexer_cli_runner import IndexerCliRunSpec, run_indexer_cli  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the image indexing command."""
    parser = build_indexer_command_parser(
        IndexerCommandParserSpec(
            description="Index images into Qdrant",
            path_flag="--images-dir",
            path_help="Directory containing images to index",
            path_required=True,
            collection_default="ihv_images",
            embedding_model_default="BAAI/bge-small-en-v1.5",
            state_flag="--state-path",
            state_default=REPO_ROOT / "data" / "image_index_state.json",
            state_help="Path to state file tracking indexed images",
            extensions_default=(".jpg", ".jpeg", ".png"),
            extensions_help="Image file extensions to index",
        )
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
    return parser


def _run_indexer(args: Any) -> dict[str, object]:
    """Map parsed CLI arguments onto the image indexer entrypoint."""
    return index_images(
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


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: index images into Qdrant (OCR and/or captioning)."""
    return run_indexer_cli(
        IndexerCliRunSpec(
            parser=_build_parser(),
            run_indexer=_run_indexer,
            summary_style="multiline",
            summary_label="Indexing complete",
        ),
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
