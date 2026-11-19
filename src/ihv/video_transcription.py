"""Extract video audio and normalize Whisper output for video indexing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ihv.chunk_models import VideoTextSegment
from common.io.subprocess_helpers import require_binary, run_text_command
from ihv.video_extract import format_timestamp


def extract_audio(video_path: Path, audio_path: Path) -> None:
    """Extract a mono 16 kHz WAV track for Whisper transcription.

    Args:
        video_path: Source video file.
        audio_path: Destination path for the extracted WAV file.

    Raises:
        FileNotFoundError: Raised when ``ffmpeg`` is unavailable on ``PATH``.
        subprocess.CalledProcessError: Raised when the ffmpeg subprocess fails.
    """

    ffmpeg = require_binary("ffmpeg")
    run_text_command(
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
        ],
        check=True,
    )


def transcribe_with_whisper(audio_path: Path, model_name: str) -> list[dict[str, Any]]:
    """Transcribe extracted audio with Whisper and return raw segment dictionaries.

    Args:
        audio_path: WAV file to transcribe.
        model_name: Whisper model name to load.

    Returns:
        Raw Whisper segment dictionaries, or an empty list when the response does not contain a
        segment list.

    Raises:
        ImportError: Raised when ``openai-whisper`` is not installed.
    """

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


def build_transcript_segments(
    *,
    source_path: str,
    transcript_segments: list[dict[str, Any]],
) -> list[VideoTextSegment]:
    """Convert Whisper transcript spans into indexed video-text segments.

    Args:
        source_path: Source video path recorded on each emitted segment.
        transcript_segments: Raw Whisper transcript span dictionaries.

    Returns:
        Normalized text segments labeled with transcript timestamps.
    """

    segments: list[VideoTextSegment] = []
    for segment in transcript_segments:
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        t_start = float(segment.get("start", 0.0))
        t_end = float(segment.get("end", t_start))
        stamp = f"{format_timestamp(t_start)}-{format_timestamp(t_end)}"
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


__all__ = [
    "build_transcript_segments",
    "extract_audio",
    "transcribe_with_whisper",
]
