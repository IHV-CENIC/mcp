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
from dataclasses import dataclass
from pathlib import Path

from ihv import indexing_results, indexing_upsert
from ihv.indexing_progress import IndexingRunContext
from ihv.artifact_chunking import chunk_video_segments
from ihv.chunk_models import (
    VideoTextSegment,
)
from ihv.file_discovery import iter_files_by_extensions
from ihv.indexer_entrypoint_helpers import (
    IndexerRunSettings,
    TypedIndexerEntrypointRequest,
    run_typed_indexer_entrypoint,
)
from ihv.qdrant_payload_factories import (
    VideoPayloadFactoryRequest,
    build_video_payload_factory,
)
from ihv.video_extract import build_keyframe_segments, extract_keyframes
from ihv.video_transcription import (
    build_transcript_segments,
    extract_audio,
    transcribe_with_whisper,
)


@dataclass(frozen=True)
class VideoIndexRequest:
    """Configure extraction and indexing for one video-directory run.

    Args:
        run: Shared source, Qdrant target, and incremental execution settings.
        target_tokens: Approximate token budget for each text chunk.
        overlap_tokens: Token overlap preserved between adjacent chunks.
        use_asr: Whether to extract transcript text from each video's audio track.
        whisper_model: Whisper model name used when ASR is enabled.
        keyframe_mode: Keyframe extraction mode passed to the video helpers.
        keyframe_interval: Optional seconds-between-keyframes override.
        max_keyframes: Optional cap on keyframes extracted per video.
        use_ocr: Whether to run OCR against extracted keyframes.
        use_caption: Whether to generate captions for extracted keyframes.
    """

    run: IndexerRunSettings
    target_tokens: int = 300
    overlap_tokens: int = 50
    use_asr: bool = True
    whisper_model: str = "base"
    keyframe_mode: str = "keyframes"
    keyframe_interval: float | None = None
    max_keyframes: int | None = None
    use_ocr: bool = True
    use_caption: bool = False


def index_videos(request: VideoIndexRequest) -> dict[str, object]:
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
        request: Shared run settings plus video extraction and chunking policy.

    Returns:
        A summary dictionary containing processed, skipped, and failed path counts plus
        collection/state metadata from the shared indexing runtime.
    """

    def _index_video_path(
        context: IndexingRunContext,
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
            if request.use_asr:
                audio_path = temp_path / "audio.wav"
                extract_audio(video_path, audio_path)
                transcript_segments = transcribe_with_whisper(
                    audio_path,
                    request.whisper_model,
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
                mode=request.keyframe_mode,
                interval_seconds=request.keyframe_interval,
                max_frames=request.max_keyframes,
            )
            segments.extend(
                build_keyframe_segments(
                    source_path=source_path,
                    frames=frames,
                    use_ocr=request.use_ocr,
                    use_caption=request.use_caption,
                )
            )

        if not segments:
            return indexing_results.build_unprocessed_result(
                status="skipped", error="No transcript or keyframe text extracted"
            )

        chunks = chunk_video_segments(
            segments,
            last_modified=mtime_iso,
            target_tokens=request.target_tokens,
            overlap_tokens=request.overlap_tokens,
            chunk_id_kind="video",
        )
        build_payload = build_video_payload_factory(
            VideoPayloadFactoryRequest(video_url=source_path)
        )

        return indexing_upsert.upsert_processed_chunk_result(
            indexing_upsert.ProcessedChunkUpsertRequest(
                context=context,
                collection=request.run.collection,
                chunks=chunks,
                build_payload=build_payload,
            )
        )

    return run_typed_indexer_entrypoint(
        TypedIndexerEntrypointRequest(
            run=request.run,
            default_extensions=[".mp4", ".mov", ".mkv", ".avi", ".webm"],
            chunk_schema_version=1,
            extra_config_fields={
                "target_tokens": int(request.target_tokens),
                "overlap_tokens": int(request.overlap_tokens),
                "use_asr": request.use_asr,
                "whisper_model": request.whisper_model,
                "keyframe_mode": request.keyframe_mode,
                "keyframe_interval": request.keyframe_interval,
                "max_keyframes": request.max_keyframes,
                "use_ocr": request.use_ocr,
                "use_caption": request.use_caption,
            },
            discover_paths=iter_files_by_extensions,
            process_path=_index_video_path,
        )
    )


__all__ = ["VideoIndexRequest", "index_videos"]
