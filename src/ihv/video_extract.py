"""Video extraction helpers shared by video indexing workflows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ihv.chunk_models import VideoTextSegment
from ihv.image_extract import extract_image_text
from ihv.subprocess_helpers import require_binary, run_text_command


@dataclass(frozen=True)
class VideoFrame:
    """A keyframe extracted from a video file.

    Attributes:
        path: Filesystem path to the extracted frame image.
        t_seconds: Frame timestamp in seconds relative to the source video.
    """

    path: Path
    t_seconds: float


def probe_time_base(video_path: Path) -> float:
    """Return the ffprobe-reported time-base multiplier for a video's primary stream.

    Args:
        video_path: Video file to inspect with ``ffprobe``.

    Returns:
        Time-base multiplier used to convert frame PTS values into seconds.

    Raises:
        FileNotFoundError: Raised when ``ffprobe`` is unavailable on ``PATH``.
        subprocess.CalledProcessError: Raised when ``ffprobe`` fails and ``check=True`` is
            honored by the subprocess helper.
    """
    ffprobe = require_binary("ffprobe")
    output = run_text_command(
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
        ],
        check=True,
    ).stdout.strip()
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


def format_timestamp(seconds: float) -> str:
    """Format seconds into the transcript/keyframe timestamp label used by indexing.

    Args:
        seconds: Timestamp in seconds.

    Returns:
        Timestamp string in ``MM:SS.ss`` or ``HH:MM:SS.ss`` form.
    """
    if seconds < 0:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"
    return f"{minutes:02d}:{secs:05.2f}"


def extract_keyframes(
    *,
    video_path: Path,
    output_dir: Path,
    mode: str,
    interval_seconds: float | None,
    max_frames: int | None,
) -> list[VideoFrame]:
    """Extract keyframes from a video using interval or I-frame selection.

    Args:
        video_path: Source video file.
        output_dir: Directory where extracted frame images should be written.
        mode: Extraction mode, either ``interval`` or an I-frame-selection mode.
        interval_seconds: Interval used for ``interval`` mode.
        max_frames: Optional cap on the number of returned frames.

    Returns:
        Extracted keyframes with their output paths and timestamps.

    Raises:
        ValueError: Raised when ``mode`` is ``interval`` without a positive
            ``interval_seconds`` value.
        FileNotFoundError: Raised when ``ffmpeg`` or ``ffprobe`` is unavailable.
        subprocess.CalledProcessError: Raised when the ffmpeg/ffprobe subprocess fails.
    """
    ffmpeg = require_binary("ffmpeg")
    time_base = probe_time_base(video_path)
    output_pattern = output_dir / "keyframe_%d.jpg"

    if mode == "interval":
        if not interval_seconds or interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0 for interval mode")
        fps_value = 1 / interval_seconds
        vf = f"fps={fps_value}"
    else:
        vf = "select=eq(pict_type\\,I)"

    run_text_command(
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
        ],
        check=True,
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


def transcribe_with_whisper(audio_path: Path, model_name: str) -> list[dict]:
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
    transcript_segments: list[dict],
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


def build_keyframe_segments(
    *,
    source_path: str,
    frames: list[VideoFrame],
    use_ocr: bool,
    use_caption: bool,
) -> list[VideoTextSegment]:
    """Convert extracted keyframes into indexed OCR/caption video-text segments.

    Args:
        source_path: Source video path recorded on each emitted segment.
        frames: Extracted video frames to analyze.
        use_ocr: Whether to run OCR on each frame.
        use_caption: Whether to run image captioning on each frame.

    Returns:
        Normalized text segments labeled with keyframe timestamps.
    """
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

        stamp = format_timestamp(frame.t_seconds)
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


__all__ = [
    "VideoFrame",
    "build_keyframe_segments",
    "build_transcript_segments",
    "extract_audio",
    "extract_keyframes",
    "format_timestamp",
    "probe_time_base",
    "transcribe_with_whisper",
]
