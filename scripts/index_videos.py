#!/usr/bin/env python3
"""
Index video files into Qdrant for RAG search.

Extracts transcript (ASR), keyframe OCR, and optional captions, then chunks
by time range.

Usage:
    python mcp/scripts/index_videos.py \
        --videos-dir /path/to/videos \
        --qdrant-url http://localhost:6333 \
        --collection ihv_videos \
        --state-path data/video_index_state.json
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from mcp_script_bootstrap import REPO_ROOT, ensure_mcp_src_on_path

ensure_mcp_src_on_path()

from ihv.indexer_cli_parser import (  # noqa: E402
    IndexerCommandParserSpec,
    build_indexer_command_parser,
)
from ihv.indexer_cli_arguments import (  # noqa: E402
    add_chunking_args,
    add_toggle_arg_pair,
    positive_int_or_none,
)
from ihv.indexer_cli_runner import IndexerCliRunSpec, run_indexer_cli  # noqa: E402
from ihv.video_indexer import index_videos  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the video indexing command."""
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
    """Map parsed CLI arguments onto the video indexer entrypoint."""
    return index_videos(
        videos_dir=args.videos_dir,
        qdrant_url=args.qdrant_url,
        collection=args.collection,
        embedding_model=args.embedding_model,
        state_path=args.state_path,
        target_tokens=args.target_tokens,
        overlap_tokens=args.overlap_tokens,
        extensions=args.extensions,
        use_asr=args.use_asr,
        whisper_model=args.whisper_model,
        keyframe_mode=args.keyframe_mode,
        keyframe_interval=args.keyframe_interval,
        max_keyframes=args.max_keyframes,
        use_ocr=args.use_ocr,
        use_caption=args.use_caption,
        max_files=positive_int_or_none(args.max_files),
        force_reindex=args.force_reindex,
        recreate_collection=args.recreate_collection,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: index videos into Qdrant."""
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
