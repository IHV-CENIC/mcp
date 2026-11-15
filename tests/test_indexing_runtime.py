"""Regression tests for shared MCP indexing runtime helpers."""

from __future__ import annotations

import copy
import json
import pytest
from pathlib import Path
from types import SimpleNamespace

from ihv import (
    indexing_progress,
    indexing_results,
    indexing_runtime,
    indexing_upsert,
    qdrant_embedded_upsert,
)


def test_unprocessed_result_builder_preserves_disposition_state() -> None:
    """Build exact skipped and failed results through one exported owner."""

    assert indexing_results.build_unprocessed_result(
        status="skipped",
        error="No content",
    ) == indexing_results.IndexingPathResult(
        status="skipped",
        doc_id=None,
        chunks=0,
        error="No content",
    )
    assert indexing_results.build_unprocessed_result(
        status="failed",
        error="Unreadable",
        doc_id="doc-1",
        extra_fields={"attempt": 2},
    ) == indexing_results.IndexingPathResult(
        status="failed",
        doc_id="doc-1",
        chunks=0,
        error="Unreadable",
        extra_fields={"attempt": 2},
    )
    assert indexing_results.__all__ == [
        "IndexingPathResult",
        "build_processed_result",
        "build_unprocessed_result",
    ]
    assert not hasattr(indexing_results, "build_skipped_result")
    assert not hasattr(indexing_results, "build_failed_result")


@pytest.mark.parametrize("status", ["processed", "unknown"])
def test_indexer_preserves_skip_failure_limit_and_incremental_saves(
    tmp_path: Path,
    monkeypatch,
    status: str,
) -> None:
    """Exercise real setup and iteration while replacing embedding and Qdrant I/O."""
    paths = [tmp_path / name for name in ("unchanged", "failed", "processed", "limited")]
    for path in paths:
        path.write_text("source")
    unchanged, failed, processed, _limited = paths
    config = {"chunk_schema_version": 1, "embedding_model": "fixture", "extensions": []}
    state = {
        "index_config": config,
        "docs": {
            unchanged.as_posix(): {
                "mtime": indexing_runtime._format_file_mtime_utc(unchanged.stat().st_mtime)
            }
        },
    }
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps(state))
    embedder, client = object(), object()
    calls, saves = [], []
    original_save = indexing_runtime.save_state

    def save(path, value):
        original_save(path, value)
        saves.append(copy.deepcopy(value))

    def create_embedder(**kwargs):
        assert kwargs["model_name"] == "fixture"
        assert kwargs["runtime_config"].batch_size == 8
        assert kwargs["retry_invalid_protobuf"] is True
        return embedder

    def recreate(value, **kwargs):
        assert value is client
        assert kwargs == {"collection": "docs", "recreate_collection": True}

    def process(context, path, source, mtime):
        assert context.embedder is embedder
        assert context.client is client
        assert context.embedding_batch_size == 8
        assert context.docs is context.state["docs"]
        assert context.config_changed is False
        assert source == path.as_posix()
        assert mtime == indexing_runtime._format_file_mtime_utc(path.stat().st_mtime)
        calls.append(path)
        if path == failed:
            raise RuntimeError("source unreadable")
        return indexing_results.IndexingPathResult(status=status, doc_id="doc-1", chunks=2)

    monkeypatch.setattr(indexing_runtime, "save_state", save)
    monkeypatch.setattr(indexing_progress, "save_state", save)
    monkeypatch.setattr(
        indexing_runtime,
        "load_embedding_runtime_config",
        lambda: SimpleNamespace(batch_size=8),
    )
    monkeypatch.setattr(indexing_runtime, "create_text_embedder", create_embedder)
    monkeypatch.setattr(
        indexing_runtime.qdrant_transport,
        "build_qdrant_client",
        lambda **kwargs: client,
    )
    monkeypatch.setattr(
        indexing_runtime.qdrant_transport, "recreate_collection_if_requested", recreate
    )
    request = indexing_runtime.IndexingRunRequest(
        run=indexing_runtime.IndexerRunSettings(
            root_dir=tmp_path,
            state_path=state_path,
            qdrant_url="http://qdrant.invalid",
            collection="docs",
            embedding_model="fixture",
            recreate_collection=True,
            max_files=2,
        ),
        default_extensions=[],
        chunk_schema_version=1,
        discover_paths=lambda root, extensions: iter(paths),
        process_path=process,
    )
    if status == "unknown":
        with pytest.raises(ValueError, match="unknown indexing status"):
            indexing_runtime.run_indexer(request)
        assert calls == [failed, processed]
        assert len(saves) == 2
        assert saves[-1]["docs"][processed.as_posix()]["doc_id"] == "doc-1"
        assert json.loads(state_path.read_text()) == saves[-1]
        return
    result = indexing_runtime.run_indexer(request)
    assert result == {
        "processed": 1,
        "skipped": 1,
        "failed": 1,
        "state_path": str(state_path),
        "collection": "docs",
    }
    assert calls == [failed, processed]
    assert len(saves) == 3
    assert saves[0]["docs"][failed.as_posix()]["error"] == "RuntimeError: source unreadable"
    assert processed.as_posix() not in saves[0]["docs"]
    assert saves[1]["docs"] == saves[2]["docs"]
    assert saves[-1] == json.loads(state_path.read_text())
    assert saves[1]["docs"][processed.as_posix()]["doc_id"] == "doc-1"
    for retired in (
        "IndexingContextRequest",
        "IndexingLoopRequest",
        "build_indexing_context",
        "run_indexing_loop",
    ):
        assert not hasattr(indexing_runtime, retired)


def test_processed_chunk_upsert_request_builds_result_and_upserts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Upsert processed chunks from one typed runtime request object."""
    context = indexing_progress.IndexingRunContext(
        state_path=tmp_path / "state.json",
        state={},
        docs={},
        config_changed=False,
        embedder=object(),
        embedding_batch_size=8,
        client=object(),
    )
    chunk = SimpleNamespace(doc_id="doc-1", text="index me")
    upsert_state = qdrant_embedded_upsert.QdrantUpsertState()
    calls: dict[str, object] = {}

    def build_payload(payload_chunk) -> dict[str, object]:
        calls["payload_chunk"] = payload_chunk
        return {"doc_id": payload_chunk.doc_id}

    def upsert_embedded_chunks(
        request: qdrant_embedded_upsert.QdrantEmbeddedUpsertRequest,
    ):
        calls["upsert"] = {
            "client": request.client,
            "collection": request.collection,
            "chunks": list(request.chunks),
            "embedder": request.embedder,
            "batch_size": request.batch_size,
            "build_payload": request.build_payload,
            "doc_id": request.doc_id,
            "state": request.state,
            "payload": request.build_payload(chunk),
        }
        return qdrant_embedded_upsert.QdrantUpsertState(
            collection_ready=True,
            vector_size=2,
        )

    monkeypatch.setattr(
        qdrant_embedded_upsert,
        "upsert_embedded_chunks",
        upsert_embedded_chunks,
    )

    result, next_state = indexing_upsert.upsert_processed_chunks(
        indexing_upsert.ProcessedChunkUpsertRequest(
            context=context,
            collection="docs",
            chunks=[chunk],
            build_payload=build_payload,
            extra_fields={"phase": "test"},
            upsert_state=upsert_state,
        )
    )

    assert result == indexing_results.IndexingPathResult(
        status="processed",
        doc_id="doc-1",
        chunks=1,
        extra_fields={"phase": "test"},
    )
    assert next_state == qdrant_embedded_upsert.QdrantUpsertState(
        collection_ready=True,
        vector_size=2,
    )
    assert calls["payload_chunk"] is chunk
    assert calls["upsert"] == {
        "client": context.client,
        "collection": "docs",
        "chunks": [chunk],
        "embedder": context.embedder,
        "batch_size": 8,
        "build_payload": build_payload,
        "doc_id": "doc-1",
        "state": upsert_state,
        "payload": {"doc_id": "doc-1"},
    }
