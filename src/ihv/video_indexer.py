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

from ihv import indexing_results, indexing_runtime, indexing_upsert
from ihv.artifact_chunking import chunk_video_segments
from ihv.chunk_models import (
    VideoTextSegment,
)
from ihv.file_discovery import iter_files_by_extensions
from ihv.indexer_entrypoint_helpers import (
    TypedIndexerEntrypointRequest,
    run_typed_indexer_entrypoint,
)
from ihv.qdrant_payloads import VideoPayloadFactoryRequest, build_video_payload_factory
from ihv.video_extract import build_keyframe_segments, extract_keyframes
from ihv.video_transcription import (
    build_transcript_segments,
    extract_audio,
    transcribe_with_whisper,
)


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
    """Index video files into Qdrant with ASR and keyframe-derived text.

    This entrypoint shares the common indexing runtime used by the PDF, code, and image
    indexers. It keeps a JSON state file keyed by source path so unchanged videos can be
    skipped unless either the indexer configuration changes or ``force_reindex`` is enabled.

    Environment variables (optional):
        - ``QDRANT_API_KEY``: API key when the target Qdrant deployment requires auth.
        - ``FASTEMBED_CACHE_PATH``: Directory used by ``fastembed`` for model cache.
        - ``EMBEDDING_THREADS``: Thread count passed to the embedder.
        - ``EMBEDDING_CUDA``: Enable CUDA-backed embeddings when set to a truthy token.
        - ``EMBEDDING_DEVICE_IDS``: Comma-separated GPU IDs for embedding workers.
        - ``EMBEDDING_BATCH_SIZE``: Batch size used while embedding chunk text.

    Args:
        videos_dir: Directory containing video files to index.
        qdrant_url: Base URL for the target Qdrant deployment.
        collection: Qdrant collection name that receives the upserted chunks.
        embedding_model: ``fastembed`` model identifier used to embed chunk text.
        state_path: Path to the JSON state file used for incremental indexing.
        target_tokens: Approximate token budget for each text chunk.
        overlap_tokens: Token overlap preserved between adjacent chunks.
        extensions: Optional video extensions to index instead of the default set.
        use_asr: Whether to extract transcript text from the video's audio track.
        whisper_model: Whisper model name used when ``use_asr`` is enabled.
        keyframe_mode: Keyframe extraction mode passed to the video extraction helpers.
        keyframe_interval: Optional seconds-between-keyframes override.
        max_keyframes: Optional cap on the number of keyframes extracted per video.
        use_ocr: Whether to run OCR against extracted keyframes.
        use_caption: Whether to generate captions for extracted keyframes.
        max_files: Optional maximum number of files to process.
        force_reindex: Reprocess videos even when the state file says they are unchanged.
        recreate_collection: Delete and recreate the collection before indexing.

    Returns:
        A summary dictionary containing processed, skipped, and failed path counts plus
        collection/state metadata from the shared indexing runtime.
    """

    def _index_video_path(
        context: indexing_runtime.IndexingRunContext,
        video_path: Path,
        source_path: str,
        mtime_iso: str,
    ) -> indexing_results.IndexingPathResult:
        """Extract searchable text from one video and upsert its chunks.

        Args:
            context: Shared indexing runtime context for embeddings and Qdrant access.
            video_path: Local video file being processed.
            source_path: Stable source-path string recorded in chunk payloads.
            mtime_iso: Last-modified timestamp captured for incremental state tracking.

        Returns:
            A processed or skipped path result produced by the shared indexing runtime.
        """
        segments: list[VideoTextSegment] = []

        with tempfile.TemporaryDirectory(prefix="ihv-video-") as temp_dir:
            temp_path = Path(temp_dir)
            if use_asr:
                audio_path = temp_path / "audio.wav"
                extract_audio(video_path, audio_path)
                transcript_segments = transcribe_with_whisper(
                    audio_path,
                    whisper_model,
                )
                segments.extend(
                    build_transcript_segments(
                        source_path=source_path,
                        transcript_segments=transcript_segments,
                    )
                )

            frames = extract_keyframes(
                video_path=video_path,
                output_dir=temp_path,
                mode=keyframe_mode,
                interval_seconds=keyframe_interval,
                max_frames=max_keyframes,
            )
            segments.extend(
                build_keyframe_segments(
                    source_path=source_path,
                    frames=frames,
                    use_ocr=use_ocr,
                    use_caption=use_caption,
                )
            )

        if not segments:
            return indexing_results.build_skipped_result(
                error="No transcript or keyframe text extracted"
            )

        chunks = chunk_video_segments(
            segments,
            last_modified=mtime_iso,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
            chunk_id_kind="video",
        )
        build_payload = build_video_payload_factory(
            VideoPayloadFactoryRequest(video_url=source_path)
        )

        return indexing_upsert.upsert_processed_chunk_result(
            indexing_upsert.ProcessedChunkUpsertRequest(
                context=context,
                collection=collection,
                chunks=chunks,
                build_payload=build_payload,
            )
        )

    return run_typed_indexer_entrypoint(
        TypedIndexerEntrypointRequest(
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
            chunk_schema_version=1,
            extra_config_fields={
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
            discover_paths=iter_files_by_extensions,
            process_path=_index_video_path,
        )
    )
