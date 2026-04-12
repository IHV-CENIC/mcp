"""Video indexing utilities for Qdrant.

This module indexes videos into a Qdrant collection by:

1) Discovering video files under a directory.
2) Extracting transcripts (ASR), plus keyframe OCR/captions.
3) Chunking text by time range.
4) Embedding chunks with `fastembed` and upserting into Qdrant.

It shares state-file and index runtime helpers with the PDF/code/image
indexers in `ihv.indexing_runtime`.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from ihv import indexing_runtime
from ihv import video_extract as VIDEO_EXTRACT
from ihv.artifact_chunking import chunk_video_segments
from ihv.chunk_models import (
    VideoTextSegment,
)
from ihv.file_discovery import iter_files_by_extensions
from ihv.indexer_entrypoint_helpers import run_indexer_entrypoint
from ihv.qdrant_helpers import build_video_payload_factory


def index_videos(
    *,
    videos_dir: Path,
    qdrant_url: str,
    collection: str,
    embedding_model: str,
    state_path: Path,
    target_tokens: int = 300,
    overlap_tokens: int = 50,
    extensions: list[str] | None = None,
    use_asr: bool = True,
    whisper_model: str = "base",
    keyframe_mode: str = "keyframes",
    keyframe_interval: float | None = None,
    max_keyframes: int | None = None,
    use_ocr: bool = True,
    use_caption: bool = False,
    max_files: int | None = None,
    force_reindex: bool = False,
    recreate_collection: bool = False,
) -> dict:
    """Index video files into Qdrant with ASR + keyframe OCR/captions."""
    build_current_config = indexing_runtime.make_index_config_builder(
        chunk_schema_version=1,
        embedding_model=embedding_model,
        extra_fields={
            "target_tokens": int(target_tokens),
            "overlap_tokens": int(overlap_tokens),
            "use_asr": use_asr,
            "whisper_model": whisper_model,
            "keyframe_mode": keyframe_mode,
            "keyframe_interval": keyframe_interval,
            "max_keyframes": max_keyframes,
            "use_ocr": use_ocr,
            "use_caption": use_caption,
        },
    )

    def _index_video_path(
        context: indexing_runtime.IndexingRunContext,
        video_path: Path,
        source_path: str,
        mtime_iso: str,
    ) -> indexing_runtime.IndexingPathResult:
        segments: list[VideoTextSegment] = []

        with tempfile.TemporaryDirectory(prefix="ihv-video-") as temp_dir:
            temp_path = Path(temp_dir)
            if use_asr:
                audio_path = temp_path / "audio.wav"
                VIDEO_EXTRACT.extract_audio(video_path, audio_path)
                transcript_segments = VIDEO_EXTRACT.transcribe_with_whisper(
                    audio_path,
                    whisper_model,
                )
                segments.extend(
                    VIDEO_EXTRACT.build_transcript_segments(
                        source_path=source_path,
                        transcript_segments=transcript_segments,
                    )
                )

            frames = VIDEO_EXTRACT.extract_keyframes(
                video_path=video_path,
                output_dir=temp_path,
                mode=keyframe_mode,
                interval_seconds=keyframe_interval,
                max_frames=max_keyframes,
            )
            segments.extend(
                VIDEO_EXTRACT.build_keyframe_segments(
                    source_path=source_path,
                    frames=frames,
                    use_ocr=use_ocr,
                    use_caption=use_caption,
                )
            )

        if not segments:
            return indexing_runtime.build_skipped_result(
                error="No transcript or keyframe text extracted"
            )

        chunks = chunk_video_segments(
            segments,
            last_modified=mtime_iso,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
            chunk_id_kind="video",
        )
        build_payload = build_video_payload_factory(video_url=source_path)

        result, _ = indexing_runtime.upsert_processed_chunks(
            context,
            collection=collection,
            chunks=chunks,
            build_payload=build_payload,
        )
        return result

    return run_indexer_entrypoint(
        root_dir=videos_dir,
        extensions=extensions,
        default_extensions=[".mp4", ".mov", ".mkv", ".avi", ".webm"],
        state_path=state_path,
        qdrant_url=qdrant_url,
        collection=collection,
        embedding_model=embedding_model,
        recreate_collection=recreate_collection,
        force_reindex=force_reindex,
        max_files=max_files,
        build_current_config=build_current_config,
        discover_paths=iter_files_by_extensions,
        process_path=_index_video_path,
    )
