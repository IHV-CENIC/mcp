"""Run the package-owned CLI for indexing videos into Qdrant.

The :mod:`ihv.video_indexer` module owns ASR, keyframe, OCR, and caption processing. This
module owns command-line argument parsing and summary rendering for the supported
``python -m ihv.index_videos`` entrypoint.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ihv.indexer_cli_arguments import (
    add_chunking_args,
    add_toggle_arg_pair,
    positive_int_or_none,
)
from ihv.indexer_cli_parser import (
    IndexerCommandParserSpec,
    build_indexer_command_parser,
)
from ihv.indexer_entrypoint_helpers import IndexerRunSettings
from ihv.indexer_cli_runner import IndexerCliRunSpec, run_indexer_cli
from ihv.video_indexer import VideoIndexRequest, index_videos


REPO_ROOT = Path(__file__).resolve().parents[3]


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the video indexing command.

    Returns:
        Parser containing shared index settings and video extraction controls.
    """

    parser = build_indexer_command_parser(
        IndexerCommandParserSpec(
            description="Index videos into Qdrant",
            path_flag="--videos-dir",
            path_help="Directory containing videos to index",
            path_required=True,
            collection_default="ihv_videos",
            embedding_model_default="BAAI/bge-small-en-v1.5",
            state_flag="--state-path",
            state_default=REPO_ROOT / "data" / "video_index_state.json",
            state_help="Path to state file tracking indexed videos",
            extensions_default=(".mp4", ".mov", ".mkv", ".avi", ".webm"),
            extensions_help="Video file extensions to index",
        )
    )
    add_chunking_args(parser, target_default=300, overlap_default=50)
    add_toggle_arg_pair(
        parser,
        enabled_flag="--use-asr",
        disabled_flag="--no-asr",
        dest="use_asr",
        default=True,
        enabled_help="Extract transcript using ASR (openai-whisper)",
        disabled_help="Skip transcript extraction",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="Whisper model name",
    )
    parser.add_argument(
        "--keyframe-mode",
        choices=["keyframes", "interval"],
        default="keyframes",
        help="Keyframe extraction mode",
    )
    parser.add_argument(
        "--keyframe-interval",
        type=float,
        help="Seconds between frames for interval mode",
    )
    parser.add_argument(
        "--max-keyframes",
        type=int,
        help="Maximum number of keyframes to process per video",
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
        help="Generate keyframe captions (requires BLIP + torch)",
    )
    return parser


def _run_indexer(args: Any) -> dict[str, object]:
    """Map parsed CLI arguments onto the video indexer entrypoint.

    Args:
        args: Parsed shared and video-specific command arguments.

    Returns:
        Standard processed, skipped, and failed indexing summary.
    """

    return index_videos(
        VideoIndexRequest(
            run=IndexerRunSettings(
                root_dir=args.videos_dir,
                state_path=args.state_path,
                qdrant_url=args.qdrant_url,
                collection=args.collection,
                embedding_model=args.embedding_model,
                extensions=args.extensions,
                max_files=positive_int_or_none(args.max_files),
                force_reindex=args.force_reindex,
                recreate_collection=args.recreate_collection,
            ),
            target_tokens=args.target_tokens,
            overlap_tokens=args.overlap_tokens,
            use_asr=args.use_asr,
            whisper_model=args.whisper_model,
            keyframe_mode=args.keyframe_mode,
            keyframe_interval=args.keyframe_interval,
            max_keyframes=args.max_keyframes,
            use_ocr=args.use_ocr,
            use_caption=args.use_caption,
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the video-indexing CLI and return its process exit code.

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
