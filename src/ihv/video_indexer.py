"""Video indexing utilities for Qdrant.

This module indexes videos into a Qdrant collection by:

1) Discovering video files under a directory.
2) Extracting transcripts (ASR), plus keyframe OCR/captions.
3) Chunking text by time range.
4) Embedding chunks with `fastembed` and upserting into Qdrant.

It shares state-file and collection-management helpers with the PDF/code/image
indexers in `ihv.indexer`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct

from ihv.chunking import VideoTextSegment, chunk_video_segments, iso_utc_from_mtime
from ihv.image_extract import extract_image_text
from ihv.indexer import (
    _delete_doc_points,
    _ensure_collection,
    load_state,
    save_state,
)


@dataclass(frozen=True)
class VideoFrame:
    """A keyframe extracted from a video file."""

    path: Path
    t_seconds: float


def iter_video_files(
    root: str | Path, *, extensions: list[str] | None = None
) -> list[Path]:
    """Find video files under a directory."""
    if extensions is None:
        extensions = [".mp4", ".mov", ".mkv", ".avi", ".webm"]

    root_path = Path(root)
    matches: list[Path] = []
    for ext in extensions:
        for path in root_path.rglob(f"*{ext}"):
            if any(
                part.startswith(".")
                or part
                in {
                    "__pycache__",
                    "node_modules",
                    "build",
                    "dist",
                    "target",
                    "venv",
                    ".venv",
                    "__MACOSX",
                }
                for part in path.parts
            ):
                continue
            if path.name.startswith("._"):
                continue
            matches.append(path)
    return matches


def _require_binary(name: str) -> str:
    binary = shutil.which(name)
    if not binary:
        raise FileNotFoundError(f"Required binary not found in PATH: {name}")
    return binary


def _run_process(args: list[str]) -> str:
    result = subprocess.run(
        args,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _ffprobe_time_base(video_path: Path) -> float:
    ffprobe = _require_binary("ffprobe")
    output = _run_process(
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
    ffmpeg = _require_binary("ffmpeg")
    time_base = _ffprobe_time_base(video_path)
    output_pattern = output_dir / "keyframe_%d.jpg"

    if mode == "interval":
        if not interval_seconds or interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0 for interval mode")
        fps_value = 1 / interval_seconds
        vf = f"fps={fps_value}"
    else:
        vf = "select=eq(pict_type\\,I)"

    _run_process(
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
    ffmpeg = _require_binary("ffmpeg")
    _run_process(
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
    state = load_state(state_path)
    docs: dict = state.setdefault("docs", {})

    current_config = {
        "chunk_schema_version": 1,
        "embedding_model": str(embedding_model),
        "extensions": extensions or [".mp4", ".mov", ".mkv", ".avi", ".webm"],
        "target_tokens": int(target_tokens),
        "overlap_tokens": int(overlap_tokens),
        "use_asr": use_asr,
        "whisper_model": whisper_model,
        "keyframe_mode": keyframe_mode,
        "keyframe_interval": keyframe_interval,
        "max_keyframes": max_keyframes,
        "use_ocr": use_ocr,
        "use_caption": use_caption,
    }
    previous_config = state.get("index_config")
    config_changed = previous_config != current_config
    if config_changed:
        state["index_config"] = current_config
        save_state(state_path, state)

    embedding_threads_env = os.environ.get("EMBEDDING_THREADS", "")
    embedding_threads = (
        int(embedding_threads_env)
        if embedding_threads_env.strip().isdigit() and int(embedding_threads_env) > 0
        else None
    )
    embedding_cuda = os.environ.get("EMBEDDING_CUDA", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    embedding_device_ids_env = os.environ.get("EMBEDDING_DEVICE_IDS", "")
    embedding_device_ids = [
        int(x) for x in embedding_device_ids_env.split(",") if x.strip().isdigit()
    ] or None
    embedding_batch_env = os.environ.get("EMBEDDING_BATCH_SIZE", "")
    embedding_batch_size = (
        int(embedding_batch_env)
        if embedding_batch_env.strip().isdigit() and int(embedding_batch_env) > 0
        else 64
    )

    embedder = TextEmbedding(
        model_name=embedding_model,
        threads=embedding_threads,
        cuda=embedding_cuda,
        device_ids=embedding_device_ids,
    )

    qdrant_api_key = os.environ.get("QDRANT_API_KEY")
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

    if recreate_collection:
        try:
            client.delete_collection(collection_name=collection)
        except Exception:
            pass

    processed = 0
    skipped = 0
    failed = 0

    for video_path in iter_video_files(videos_dir, extensions=extensions):
        if max_files is not None and processed + skipped >= max_files:
            break

        source_path = video_path.as_posix()
        mtime = video_path.stat().st_mtime
        mtime_iso = iso_utc_from_mtime(mtime)

        prev = docs.get(source_path)
        if (
            not force_reindex
            and not config_changed
            and prev
            and prev.get("mtime") == mtime_iso
            and not prev.get("error")
        ):
            skipped += 1
            continue

        try:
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
                docs[source_path] = {
                    "mtime": mtime_iso,
                    "doc_id": None,
                    "chunks": 0,
                    "error": "No transcript or keyframe text extracted",
                }
                skipped += 1
                save_state(state_path, state)
                continue

            chunks = chunk_video_segments(
                segments,
                last_modified=mtime_iso,
                target_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
                chunk_id_kind="video",
            )

            if not chunks:
                docs[source_path] = {
                    "mtime": mtime_iso,
                    "doc_id": None,
                    "chunks": 0,
                }
                processed += 1
                save_state(state_path, state)
                continue

            doc_id = chunks[0].doc_id
            vector_size: int | None = None
            collection_ready = False

            for offset in range(0, len(chunks), embedding_batch_size):
                batch_chunks = chunks[offset: offset + embedding_batch_size]
                batch_texts = [c.text for c in batch_chunks]
                batch_vectors = embedder.embed(batch_texts)

                points: list[PointStruct] = []
                for chunk, vector_nd in zip(batch_chunks, batch_vectors, strict=True):
                    vector = vector_nd.tolist()
                    if vector_size is None:
                        vector_size = len(vector)
                    if not collection_ready:
                        _ensure_collection(
                            client,
                            collection=collection,
                            vector_size=vector_size,
                        )
                        _delete_doc_points(
                            client,
                            collection=collection,
                            doc_id=doc_id,
                        )
                        collection_ready = True

                    payload = asdict(chunk)
                    payload.pop("chunk_id", None)
                    payload.setdefault("doc_type", "video")
                    payload.setdefault("path", payload.get("source_path", ""))
                    payload["video_url"] = source_path

                    points.append(
                        PointStruct(
                            id=chunk.chunk_id,
                            vector=vector,
                            payload=payload,
                        )
                    )

                if points:
                    client.upsert(
                        collection_name=collection,
                        points=points,
                    )

            docs[source_path] = {
                "mtime": mtime_iso,
                "doc_id": doc_id,
                "chunks": len(chunks),
            }
            processed += 1
            save_state(state_path, state)

        except Exception as exc:
            docs[source_path] = {
                "mtime": mtime_iso,
                "doc_id": None,
                "chunks": 0,
                "error": f"{type(exc).__name__}: {exc}",
            }
            failed += 1
            save_state(state_path, state)
            continue

    save_state(state_path, state)

    return {
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "state_path": str(state_path),
        "collection": collection,
    }
