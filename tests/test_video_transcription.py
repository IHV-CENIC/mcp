"""Focused tests for video audio extraction and transcript normalization."""

from __future__ import annotations

from pathlib import Path

from ihv import video_transcription


def test_build_transcript_segments_skips_empty_text_and_formats_timestamps() -> None:
    """Normalize non-empty Whisper spans into timestamp-labeled segments."""

    segments = video_transcription.build_transcript_segments(
        source_path="videos/clip.mp4",
        transcript_segments=[
            {"text": "  hello  ", "start": 1.0, "end": 2.5},
            {"text": "  "},
        ],
    )

    assert len(segments) == 1
    assert segments[0].source_path == "videos/clip.mp4"
    assert segments[0].t_start == 1.0
    assert segments[0].t_end == 2.5
    assert segments[0].text == "Transcript [00:01.00-00:02.50]: hello"


def test_extract_audio_builds_expected_ffmpeg_command(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Request mono 16 kHz WAV output from the shared ffmpeg runner."""

    commands: list[tuple[list[str], bool]] = []
    monkeypatch.setattr(video_transcription, "require_binary", lambda _name: "ffmpeg")

    def fake_run(command: list[str], *, check: bool) -> None:
        commands.append((command, check))

    monkeypatch.setattr(video_transcription, "run_text_command", fake_run)
    video_path = tmp_path / "clip.mp4"
    audio_path = tmp_path / "audio.wav"

    video_transcription.extract_audio(video_path, audio_path)

    assert commands == [
        (
            [
                "ffmpeg",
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
            True,
        )
    ]
