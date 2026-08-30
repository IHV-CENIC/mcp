"""Run the package-owned CLI for indexing images into Qdrant.

The :mod:`ihv.image_indexer` module owns OCR and caption processing. This module owns
command-line argument parsing and summary rendering for the supported
``python -m ihv.index_images`` entrypoint.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ihv.image_indexer import ImageIndexRequest, index_images
from ihv.indexer_cli_arguments import add_toggle_arg_pair
from ihv.indexer_cli_parser import (
    IndexerCommandParserSpec,
    build_indexer_command_parser,
)
from ihv.indexer_cli_runner import (
    IndexerCliRunSpec,
    build_indexer_run_settings,
    run_indexer_cli,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
_PARSER_SPEC = IndexerCommandParserSpec(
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


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the image indexing command.

    Returns:
        Parser containing shared index settings and image extraction controls.
    """

    parser = build_indexer_command_parser(_PARSER_SPEC)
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


def _run_indexer(args: argparse.Namespace) -> dict[str, object]:
    """Map parsed CLI arguments onto the image indexer entrypoint.

    Args:
        args: Parsed shared and image-specific command arguments.

    Returns:
        Standard processed, skipped, and failed indexing summary.
    """

    return index_images(
        ImageIndexRequest(
            run=build_indexer_run_settings(args, _PARSER_SPEC),
            use_ocr=args.use_ocr,
            use_caption=args.use_caption,
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the image-indexing CLI and return its process exit code.

    Args:
        argv: Optional command-line arguments excluding the executable name.

    Returns:
        A process-style status code after indexing or parser handling completes.
    """

    return run_indexer_cli(
        IndexerCliRunSpec(
            parser=_build_parser(),
            run_indexer=_run_indexer,
        ),
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
