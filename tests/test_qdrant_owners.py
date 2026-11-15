"""Regression tests for direct Qdrant transport and embedded-upsert owners."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from ihv import qdrant_embedded_upsert, qdrant_transport


REPO_ROOT = Path(__file__).resolve().parents[1]
MCP_PACKAGE = REPO_ROOT / "src" / "ihv"


class FakeVector:
    """Minimal vector object matching the embedder output contract."""

    def __init__(self, values: list[float]) -> None:
        self.values = values

    def tolist(self) -> list[float]:
        """Return vector values in the shape expected by Qdrant payloads."""
        return self.values


class FakeEmbedder:
    """Embedding fake that records each text batch."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[FakeVector]:
        """Return deterministic vectors for one requested text batch."""
        self.batches.append(texts)
        return [FakeVector([float(index), 1.0]) for index, _ in enumerate(texts, start=1)]


class FakeClient:
    """Qdrant client fake that records upsert calls."""

    def __init__(self) -> None:
        self.upserts: list[dict[str, object]] = []

    def upsert(self, *, collection_name: str, points: list[object]) -> None:
        """Record one Qdrant upsert call."""
        self.upserts.append(
            {
                "collection_name": collection_name,
                "points": points,
            }
        )


def test_qdrant_client_uses_shared_environment_timeout(monkeypatch) -> None:
    """Apply the explicit runtime timeout to indexer-owned Qdrant clients."""

    calls: list[dict[str, object]] = []

    def build_client(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setenv("QDRANT_API_KEY", "test-key")
    monkeypatch.setenv("QDRANT_TIMEOUT_SECONDS", "60")
    monkeypatch.setattr(qdrant_transport, "QdrantClient", build_client)

    qdrant_transport.build_qdrant_client(qdrant_url="http://qdrant:6333")

    assert calls == [
        {
            "url": "http://qdrant:6333",
            "api_key": "test-key",
            "timeout": 60,
        }
    ]


def test_qdrant_embedded_upsert_request_batches_and_deletes_doc_points(
    monkeypatch,
) -> None:
    """Embed and upsert chunk batches through the direct transport owner."""
    client = FakeClient()
    embedder = FakeEmbedder()
    chunks = [
        SimpleNamespace(chunk_id="chunk-1", text="alpha"),
        SimpleNamespace(chunk_id="chunk-2", text="beta"),
    ]
    calls: dict[str, object] = {}

    def ensure_collection(client_arg, *, collection: str, vector_size: int) -> None:
        calls["ensure"] = (client_arg, collection, vector_size)

    def delete_doc_points(client_arg, *, collection: str, doc_id: str) -> None:
        calls["delete"] = (client_arg, collection, doc_id)

    monkeypatch.setattr(qdrant_transport, "ensure_collection", ensure_collection)
    monkeypatch.setattr(qdrant_transport, "delete_doc_points", delete_doc_points)

    state = qdrant_embedded_upsert.upsert_embedded_chunks(
        qdrant_embedded_upsert.QdrantEmbeddedUpsertRequest(
            client=client,
            collection="docs",
            chunks=chunks,
            embedder=embedder,
            batch_size=2,
            build_payload=lambda chunk: {"text": chunk.text},
            doc_id="doc-1",
        )
    )

    assert state == qdrant_embedded_upsert.QdrantUpsertState(
        collection_ready=True,
        vector_size=2,
    )
    assert embedder.batches == [["alpha", "beta"]]
    assert calls["ensure"] == (client, "docs", 2)
    assert calls["delete"] == (client, "docs", "doc-1")
    assert len(client.upserts) == 1
    assert client.upserts[0]["collection_name"] == "docs"
    points = client.upserts[0]["points"]
    assert [point.id for point in points] == ["chunk-1", "chunk-2"]
    assert [point.payload for point in points] == [{"text": "alpha"}, {"text": "beta"}]


def test_qdrant_owners_are_direct_without_mixed_helper_forwarding() -> None:
    """Keep transport and embedded-upsert APIs on their direct module surfaces."""
    embedded_source = Path(qdrant_embedded_upsert.__file__).read_text(encoding="utf-8")
    runtime_source = (MCP_PACKAGE / "indexing_runtime.py").read_text(encoding="utf-8")
    upsert_source = (MCP_PACKAGE / "indexing_upsert.py").read_text(encoding="utf-8")
    server_source = (MCP_PACKAGE / "mcp_server.py").read_text(encoding="utf-8")
    point_source = (MCP_PACKAGE / "upsert_points.py").read_text(encoding="utf-8")

    assert qdrant_transport.__all__ == [
        "build_qdrant_client",
        "delete_doc_points",
        "ensure_collection",
        "recreate_collection_if_requested",
    ]
    assert qdrant_embedded_upsert.__all__ == [
        "QdrantEmbeddedUpsertRequest",
        "QdrantUpsertState",
        "upsert_embedded_chunks",
    ]
    assert not (MCP_PACKAGE / "qdrant_helpers.py").exists()
    assert "_transport_owner.ensure_collection" in embedded_source
    assert "_transport_owner.delete_doc_points" in embedded_source
    assert "from ihv import qdrant_transport" in runtime_source
    assert "from ihv import qdrant_embedded_upsert" in upsert_source
    assert "from ihv.qdrant_transport import build_qdrant_client" in server_source
    assert "from ihv.qdrant_transport import build_qdrant_client" in point_source
