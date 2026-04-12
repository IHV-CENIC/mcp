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

from ihv import indexing_runtime
from ihv.chunking import (
    VideoTextSegment,
    chunk_video_segments,
)
from ihv.file_discovery import iter_files_by_extensions
from ihv.image_extract import extract_image_text
from ihv.qdrant_helpers import (
    build_video_payload_factory,
    upsert_embedded_chunks,
)
from ihv.subprocess_helpers import require_binary, run_process


@dataclass(frozen=True)
class VideoFrame:
    """A keyframe extracted from a video file."""

    path: Path
    t_seconds: float


def _ffprobe_time_base(video_path: Path) -> float:
    ffprobe = require_binary("ffprobe")
    output = run_process(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=time_base",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ]
    )
    if "/" in output:
        num_str, denom_str = output.split("/", maxsplit=1)
        try:
            num = float(num_str)
            denom = float(denom_str)
            if denom > 0:
                return num / denom
        except ValueError:
            pass
    return 1.0


def _format_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"
    return f"{minutes:02d}:{secs:05.2f}"


def _extract_keyframes(
    *,
    video_path: Path,
    output_dir: Path,
    mode: str,
    interval_seconds: float | None,
    max_frames: int | None,
) -> list[VideoFrame]:
    ffmpeg = require_binary("ffmpeg")
    time_base = _ffprobe_time_base(video_path)
    output_pattern = output_dir / "keyframe_%d.jpg"

    if mode == "interval":
        if not interval_seconds or interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0 for interval mode")
        fps_value = 1 / interval_seconds
        vf = f"fps={fps_value}"
    else:
        vf = "select=eq(pict_type\\,I)"

    run_process(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-vsync",
            "vfr",
            "-frame_pts",
            "1",
            str(output_pattern),
        ]
    )

    frames: list[VideoFrame] = []
    for frame_path in sorted(output_dir.glob("keyframe_*.jpg")):
        pts_str = frame_path.stem.split("_", maxsplit=1)[-1]
        if not pts_str.isdigit():
            continue
        pts = int(pts_str)
        t_seconds = pts * time_base
        frames.append(VideoFrame(path=frame_path, t_seconds=t_seconds))
        if max_frames is not None and len(frames) >= max_frames:
            break
    return frames


def _extract_audio(video_path: Path, audio_path: Path) -> None:
    ffmpeg = require_binary("ffmpeg")
    run_process(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(audio_path),
        ]
    )


def _transcribe_with_whisper(audio_path: Path, model_name: str) -> list[dict]:
    try:
        import whisper  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "openai-whisper is required for ASR. Install with: pip install openai-whisper"
        ) from exc

    model = whisper.load_model(model_name)
    result = model.transcribe(str(audio_path))
    segments = result.get("segments")
    return segments if isinstance(segments, list) else []


def _build_segments_from_transcript(
    *,
    source_path: str,
    transcript_segments: list[dict],
) -> list[VideoTextSegment]:
    segments: list[VideoTextSegment] = []
    for segment in transcript_segments:
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        t_start = float(segment.get("start", 0.0))
        t_end = float(segment.get("end", t_start))
        stamp = f"{_format_timestamp(t_start)}-{_format_timestamp(t_end)}"
        labeled_text = f"Transcript [{stamp}]: {text}"
        segments.append(
            VideoTextSegment(
                source_path=source_path,
                t_start=t_start,
                t_end=t_end,
                text=labeled_text,
            )
        )
    return segments


def _build_segments_from_keyframes(
    *,
    source_path: str,
    frames: list[VideoFrame],
    use_ocr: bool,
    use_caption: bool,
) -> list[VideoTextSegment]:
    segments: list[VideoTextSegment] = []
    for frame in frames:
        image_text = extract_image_text(
            frame.path,
            use_ocr=use_ocr,
            use_caption=use_caption,
        )

        text_parts: list[str] = []
        if image_text.ocr_text:
            text_parts.append(f"OCR: {image_text.ocr_text}")
        if image_text.caption:
            text_parts.append(f"Caption: {image_text.caption}")

        combined = " ".join(text_parts).strip()
        if not combined:
            continue

        stamp = _format_timestamp(frame.t_seconds)
        labeled_text = f"Keyframe [{stamp}]: {combined}"
        segments.append(
            VideoTextSegment(
                source_path=source_path,
                t_start=frame.t_seconds,
                t_end=frame.t_seconds,
                text=labeled_text,
                frame_path=str(frame.path),
            )
        )
    return segments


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
    file_extensions = extensions or [".mp4", ".mov", ".mkv", ".avi", ".webm"]
    current_config = indexing_runtime.build_index_config(
        chunk_schema_version=1,
        embedding_model=embedding_model,
        extensions=file_extensions,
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
                _extract_audio(video_path, audio_path)
                transcript_segments = _transcribe_with_whisper(
                    audio_path,
                    whisper_model,
                )
                segments.extend(
                    _build_segments_from_transcript(
                        source_path=source_path,
                        transcript_segments=transcript_segments,
                    )
                )

            frames = _extract_keyframes(
                video_path=video_path,
                output_dir=temp_path,
                mode=keyframe_mode,
                interval_seconds=keyframe_interval,
                max_frames=max_keyframes,
            )
            segments.extend(
                _build_segments_from_keyframes(
                    source_path=source_path,
                    frames=frames,
                    use_ocr=use_ocr,
                    use_caption=use_caption,
                )
            )

        if not segments:
            return indexing_runtime.IndexingPathResult(
                status="skipped",
                doc_id=None,
                chunks=0,
                error="No transcript or keyframe text extracted",
            )

        chunks = chunk_video_segments(
            segments,
            last_modified=mtime_iso,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
            chunk_id_kind="video",
        )
        if not chunks:
            return indexing_runtime.IndexingPathResult(
                status="processed",
                doc_id=None,
                chunks=0,
            )

        doc_id = chunks[0].doc_id
        build_payload = build_video_payload_factory(video_url=source_path)

        upsert_embedded_chunks(
            client=context.client,
            collection=collection,
            chunks=chunks,
            embedder=context.embedder,
            batch_size=context.embedding_batch_size,
            build_payload=build_payload,
            doc_id=doc_id,
        )
        return indexing_runtime.IndexingPathResult(
            status="processed",
            doc_id=doc_id,
            chunks=len(chunks),
        )

    return indexing_runtime.run_indexer(
        state_path=state_path,
        current_config=current_config,
        qdrant_url=qdrant_url,
        collection=collection,
        embedding_model=embedding_model,
        recreate_collection=recreate_collection,
        paths=iter_files_by_extensions(videos_dir, extensions=file_extensions),
        force_reindex=force_reindex,
        max_files=max_files,
        process_path=_index_video_path,
    )
