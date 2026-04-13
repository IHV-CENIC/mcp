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

import sys
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parent

if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from indexer_cli_framework import (  # noqa: E402
    REPO_ROOT,
    add_chunking_args,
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
from ihv.video_indexer import index_videos  # noqa: E402


def _build_parser() -> object:
    """Build the CLI parser for the video indexing command."""
    parser = build_parser("Index videos into Qdrant")
    add_path_arg(
        parser,
        "--videos-dir",
        required=True,
        help_text="Directory containing videos to index",
    )
    add_qdrant_url_arg(parser)
    add_collection_arg(parser, default="ihv_videos")
    add_embedding_model_arg(parser, default="BAAI/bge-small-en-v1.5")
    add_state_path_arg(
        parser,
        flag="--state-path",
        default=REPO_ROOT / "data" / "video_index_state.json",
        help_text="Path to state file tracking indexed videos",
    )
    add_extensions_arg(
        parser,
        default=[".mp4", ".mov", ".mkv", ".avi", ".webm"],
        help_text="Video file extensions to index",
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
    add_max_files_arg(parser)
    add_force_reindex_arg(parser)
    add_recreate_collection_arg(parser)
    return parser


def main() -> int:
    """CLI entrypoint: index videos into Qdrant."""
    args = _build_parser().parse_args()

    result = index_videos(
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

    print_index_summary(result, style="multiline", label="Indexing complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
