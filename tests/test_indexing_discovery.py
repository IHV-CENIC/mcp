"""Regression tests for artifact discovery and shared indexing configuration."""

from __future__ import annotations

from dataclasses import fields
from inspect import signature
from pathlib import Path
import json
from types import SimpleNamespace

from ihv import (
    code_indexer,
    image_indexer,
    indexing_runtime,
    paper_indexer,
    video_indexer,
)
from ihv.indexing_runtime import (
    IndexerRunSettings,
    IndexingRunRequest,
    run_indexer,
)
from tests.indexing_test_support import RecordingIndexingPathProcessor


def test_typed_indexer_entrypoint_request_drives_discovery_and_runtime(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Pass the shared typed-indexer settings through one request object."""
    source_path = tmp_path / "source.md"
    calls: dict[str, object] = {}

    def discover_paths(root: Path, *, extensions: list[str]) -> list[Path]:
        calls["discover"] = (root, extensions)
        return [source_path]

    processor = RecordingIndexingPathProcessor(calls)

    source_path.write_text("fixture")
    client, embedder = object(), object()
    monkeypatch.setattr(
        indexing_runtime,
        "load_embedding_runtime_config",
        lambda: SimpleNamespace(batch_size=8),
    )
    monkeypatch.setattr(indexing_runtime, "create_text_embedder", lambda **kwargs: embedder)

    def build_client(**kwargs):
        calls["client"] = kwargs
        return client

    def recreate(value, **kwargs):
        calls["recreate"] = (value, kwargs)

    monkeypatch.setattr(indexing_runtime.qdrant_transport, "build_qdrant_client", build_client)
    monkeypatch.setattr(
        indexing_runtime.qdrant_transport, "recreate_collection_if_requested", recreate
    )

    result = run_indexer(
        IndexingRunRequest(
            run=IndexerRunSettings(
                root_dir=tmp_path,
                state_path=tmp_path / "state.json",
                qdrant_url="http://qdrant",
                collection="docs",
                embedding_model="bge",
                extensions=(".md",),
                max_files=3,
                force_reindex=True,
                recreate_collection=True,
            ),
            default_extensions=(".txt",),
            chunk_schema_version=7,
            extra_config_fields={"mode": "test"},
            discover_paths=discover_paths,
            process_path=processor,
        )
    )

    assert result == {
        "processed": 1,
        "skipped": 0,
        "failed": 0,
        "state_path": str(tmp_path / "state.json"),
        "collection": "docs",
    }
    assert calls["discover"] == (tmp_path, [".md"])
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["index_config"] == {
        "chunk_schema_version": 7,
        "embedding_model": "bge",
        "extensions": [".md"],
        "mode": "test",
    }
    assert calls["client"] == {"qdrant_url": "http://qdrant"}
    assert calls["recreate"] == (
        client,
        {"collection": "docs", "recreate_collection": True},
    )
    context, path, source, mtime = calls["process"]
    assert context.client is client
    assert context.embedder is embedder
    assert path == source_path
    assert source == source_path.as_posix()
    assert state["docs"][source]["mtime"] == mtime
    assert state["docs"][source]["doc_id"] == "doc-1"


def test_artifact_indexers_accept_one_typed_configuration_object() -> None:
    """Protect the consolidated request boundary from long parameter lists returning."""

    assert list(signature(code_indexer.index_code_files).parameters) == ["settings"]
    for indexer in (
        image_indexer.index_images,
        paper_indexer.index_papers,
        video_indexer.index_videos,
    ):
        assert list(signature(indexer).parameters) == ["request"]

    assert [field.name for field in fields(IndexingRunRequest)] == [
        "run",
        "default_extensions",
        "chunk_schema_version",
        "process_path",
        "extra_config_fields",
        "include_extensions_in_config",
        "discover_paths",
    ]


def test_artifact_requests_preserve_shared_run_and_specific_config(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Keep each artifact's persisted config attached to one shared run object."""

    captured: list[IndexingRunRequest] = []

    def capture_request(request: IndexingRunRequest) -> dict[str, object]:
        captured.append(request)
        return {"collection": request.run.collection}

    for module in (code_indexer, image_indexer, paper_indexer, video_indexer):
        monkeypatch.setattr(module, "run_indexer", capture_request)

    run = IndexerRunSettings(
        root_dir=tmp_path,
        state_path=tmp_path / "state.json",
        qdrant_url="http://qdrant",
        collection="artifacts",
        embedding_model="bge",
    )
    assert code_indexer.index_code_files(run) == {"collection": "artifacts"}
    assert image_indexer.index_images(
        image_indexer.ImageIndexRequest(run=run, use_ocr=False, use_caption=True)
    ) == {"collection": "artifacts"}
    assert paper_indexer.index_papers(
        paper_indexer.PaperIndexRequest(
            run=run,
            target_tokens=900,
            overlap_tokens=150,
            parent_target_tokens=1800,
            parent_overlap_tokens=75,
        )
    ) == {"collection": "artifacts"}
    assert video_indexer.index_videos(
        video_indexer.VideoIndexRequest(
            run=run,
            target_tokens=300,
            overlap_tokens=50,
            use_asr=False,
            use_caption=True,
        )
    ) == {"collection": "artifacts"}

    assert all(request.run is run for request in captured)
    assert [
        (
            request.chunk_schema_version,
            request.include_extensions_in_config,
            request.extra_config_fields,
        )
        for request in captured
    ] == [
        (3, True, None),
        (4, True, {"use_ocr": False, "use_caption": True}),
        (
            2,
            False,
            {
                "target_tokens": 900,
                "overlap_tokens": 150,
                "parent_target_tokens": 1800,
                "parent_overlap_tokens": 75,
            },
        ),
        (
            1,
            True,
            {
                "target_tokens": 300,
                "overlap_tokens": 50,
                "use_asr": False,
                "whisper_model": "base",
                "keyframe_mode": "keyframes",
                "keyframe_interval": None,
                "max_keyframes": None,
                "use_ocr": True,
                "use_caption": True,
            },
        ),
    ]
