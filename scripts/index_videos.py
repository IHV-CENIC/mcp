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
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "mcp" / "src"))

from ihv.video_indexer import index_videos  # noqa: E402


def main() -> None:
    """CLI entrypoint: index videos into Qdrant."""
    parser = argparse.ArgumentParser(description="Index videos into Qdrant")
    parser.add_argument(
        "--videos-dir",
        type=Path,
        required=True,
        help="Directory containing videos to index",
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
        default="ihv_videos",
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
        default=REPO_ROOT / "data" / "video_index_state.json",
        help="Path to state file tracking indexed videos",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        nargs="+",
        default=[".mp4", ".mov", ".mkv", ".avi", ".webm"],
        help="Video file extensions to index",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=300,
        help="Target tokens per chunk",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=50,
        help="Overlap tokens between adjacent chunks",
    )
    parser.add_argument(
        "--use-asr",
        action="store_true",
        default=True,
        help="Extract transcript using ASR (openai-whisper)",
    )
    parser.add_argument(
        "--no-asr",
        action="store_false",
        dest="use_asr",
        help="Skip transcript extraction",
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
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
        help="Generate keyframe captions (requires BLIP + torch)",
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
