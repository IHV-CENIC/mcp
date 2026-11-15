"""Regression tests for the video indexer helper handoff."""

from __future__ import annotations

from pathlib import Path

from ihv import indexing_results, indexing_upsert, video_indexer
from ihv.chunk_models import ChunkRecord, VideoTextSegment
from ihv.indexing_runtime import IndexerRunSettings
from ihv.qdrant_payload_factories import VideoPayloadFactoryRequest


def test_index_videos_uses_direct_video_extract_helpers(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Index one video path through the direct extraction helper imports."""

    calls: list[tuple[str, object]] = []
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"video")
    context = object()

    def fake_entrypoint(request):
        calls.append(("entrypoint", list(request.default_extensions)))
        process_path = request.process_path
        return {
            "result": process_path(
                context,
                video_path,
                "videos/clip.mp4",
                "2026-06-16T00:00:00Z",
            )
        }

    def fake_extract_audio(path: Path, audio_path: Path) -> None:
        calls.append(("extract_audio", (path, audio_path.name)))

    def fake_transcribe_with_whisper(
        audio_path: Path,
        model_name: str,
    ) -> list[dict[str, object]]:
        calls.append(("transcribe", (audio_path.name, model_name)))
        return [{"text": "hello", "start": 1.0, "end": 2.0}]

    def fake_build_transcript_segments(
        *,
        source_path: str,
        transcript_segments: list[dict[str, object]],
    ) -> list[VideoTextSegment]:
        calls.append(("transcript_segments", (source_path, len(transcript_segments))))
        return [
            VideoTextSegment(
                source_path=source_path,
                t_start=1.0,
                t_end=2.0,
                text="Transcript [00:01.00-00:02.00]: hello",
            )
        ]

    def fake_extract_keyframes(
        *,
        video_path: Path,
        output_dir: Path,
        mode: str,
        interval_seconds: float | None,
        max_frames: int | None,
    ) -> list[Path]:
        calls.append(("extract_keyframes", (video_path, mode, interval_seconds, max_frames)))
        return [output_dir / "keyframe_1.jpg"]

    def fake_build_keyframe_segments(
        *,
        source_path: str,
        frames: list[Path],
        use_ocr: bool,
        use_caption: bool,
    ) -> list[VideoTextSegment]:
        calls.append(("keyframe_segments", (source_path, len(frames), use_ocr, use_caption)))
        return [
            VideoTextSegment(
                source_path=source_path,
                t_start=3.0,
                t_end=3.0,
                text="Keyframe [00:03.00]: OCR: label",
                frame_path=str(frames[0]),
            )
        ]

    def fake_chunk_video_segments(
        segments: list[VideoTextSegment],
        *,
        last_modified: str,
        target_tokens: int,
        overlap_tokens: int,
        chunk_id_kind: str,
    ) -> list[ChunkRecord]:
        calls.append(
            (
                "chunk",
                (
                    len(segments),
                    last_modified,
                    target_tokens,
                    overlap_tokens,
                    chunk_id_kind,
                ),
            )
        )
        return [
            ChunkRecord(
                chunk_id="chunk-1",
                doc_id="doc-1",
                chunk_index=0,
                source_path=segments[0].source_path,
                title="clip",
                authors=None,
                year=None,
                language=None,
                page_start=1,
                page_end=1,
                last_modified=last_modified,
                text="indexed video text",
                t_start=1.0,
                t_end=3.0,
            )
        ]

    def fake_build_video_payload_factory(
        request: VideoPayloadFactoryRequest,
    ):
        calls.append(("payload_factory", request.video_url))
        return lambda chunk: {
            "video_url": request.video_url,
            "chunk_id": chunk.chunk_id,
        }

    def fake_upsert_processed_chunks(
        request: indexing_upsert.ProcessedChunkUpsertRequest,
    ) -> tuple[indexing_results.IndexingPathResult, None]:
        calls.append(
            (
                "upsert",
                (
                    request.context,
                    request.collection,
                    request.build_payload(request.chunks[0]),
                ),
            )
        )
        return (
            indexing_results.IndexingPathResult(
                status="processed",
                doc_id="doc-1",
                chunks=len(request.chunks),
            ),
            None,
        )

    monkeypatch.setattr(video_indexer, "run_indexer", fake_entrypoint)
    monkeypatch.setattr(video_indexer, "extract_audio", fake_extract_audio)
    monkeypatch.setattr(video_indexer, "transcribe_with_whisper", fake_transcribe_with_whisper)
    monkeypatch.setattr(
        video_indexer,
        "build_transcript_segments",
        fake_build_transcript_segments,
    )
    monkeypatch.setattr(video_indexer, "extract_keyframes", fake_extract_keyframes)
    monkeypatch.setattr(video_indexer, "build_keyframe_segments", fake_build_keyframe_segments)
    monkeypatch.setattr(video_indexer, "chunk_video_segments", fake_chunk_video_segments)
    monkeypatch.setattr(
        video_indexer,
        "build_video_payload_factory",
        fake_build_video_payload_factory,
    )
    monkeypatch.setattr(
        indexing_upsert,
        "upsert_processed_chunks",
        fake_upsert_processed_chunks,
    )

    result = video_indexer.index_videos(
        video_indexer.VideoIndexRequest(
            run=IndexerRunSettings(
                root_dir=tmp_path,
                state_path=tmp_path / "state.json",
                qdrant_url="http://qdrant",
                collection="videos",
                embedding_model="BAAI/bge-small-en",
                extensions=[".mp4"],
                max_files=1,
                force_reindex=True,
                recreate_collection=True,
            ),
            target_tokens=123,
            overlap_tokens=12,
            whisper_model="tiny",
            keyframe_mode="interval",
            keyframe_interval=2.5,
            max_keyframes=4,
            use_ocr=False,
            use_caption=True,
        )
    )

    assert result["result"] == indexing_results.IndexingPathResult(
        status="processed",
        doc_id="doc-1",
        chunks=1,
    )
    assert calls == [
        ("entrypoint", [".mp4", ".mov", ".mkv", ".avi", ".webm"]),
        ("extract_audio", (video_path, "audio.wav")),
        ("transcribe", ("audio.wav", "tiny")),
        ("transcript_segments", ("videos/clip.mp4", 1)),
        ("extract_keyframes", (video_path, "interval", 2.5, 4)),
        ("keyframe_segments", ("videos/clip.mp4", 1, False, True)),
        ("chunk", (2, "2026-06-16T00:00:00Z", 123, 12, "video")),
        ("payload_factory", "videos/clip.mp4"),
        (
            "upsert",
            (
                context,
                "videos",
                {"video_url": "videos/clip.mp4", "chunk_id": "chunk-1"},
            ),
        ),
    ]
