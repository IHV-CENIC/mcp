"""Regression tests for Qdrant payload request objects."""

from __future__ import annotations

from dataclasses import dataclass

from ihv import qdrant_payload_factories, qdrant_payloads


@dataclass(frozen=True)
class FakePayloadChunk:
    """Minimal dataclass chunk accepted by the shared payload builder."""

    chunk_id: str
    doc_id: str
    source_path: str
    text: str
    page_start: int = 1
    page_end: int = 1


@dataclass(frozen=True)
class FakeCodePayloadChunk:
    """Minimal code chunk carrying the symbol title parsed by its factory."""

    chunk_id: str
    doc_id: str
    source_path: str
    text: str
    title: str
    page_start: int = 1
    page_end: int = 1


def test_chunk_payload_request_applies_doc_type_path_and_extra_fields() -> None:
    """Build the shared base chunk payload from one request object."""
    chunk = FakePayloadChunk(
        chunk_id="chunk-1",
        doc_id="doc-1",
        source_path="papers/demo.pdf",
        text="payload text",
    )

    payload = qdrant_payloads.build_chunk_payload(
        qdrant_payloads.ChunkPayloadRequest(
            chunk=chunk,
            doc_type="custom",
            path="override/path",
            extra_fields={"score": 0.95},
        )
    )

    assert payload == {
        "doc_id": "doc-1",
        "source_path": "papers/demo.pdf",
        "text": "payload text",
        "page_start": 1,
        "page_end": 1,
        "doc_type": "custom",
        "path": "override/path",
        "score": 0.95,
    }


def test_chunk_payload_request_accepts_jsonl_mapping_records() -> None:
    """Build the shared base payload from a JSONL-style mapping record."""
    record = {
        "chunk_id": "chunk-1",
        "doc_id": "doc-1",
        "source_path": "papers/demo.pdf",
        "text": "payload text",
    }

    payload = qdrant_payloads.build_chunk_payload(
        qdrant_payloads.ChunkPayloadRequest(chunk=record, doc_type="paper")
    )

    assert payload == {
        "doc_id": "doc-1",
        "source_path": "papers/demo.pdf",
        "text": "payload text",
        "doc_type": "paper",
        "path": "papers/demo.pdf",
    }


def test_paper_payload_factory_request_builds_parent_and_child_payloads() -> None:
    """Build paper payloads from one typed factory request object."""
    parent_chunk = FakePayloadChunk(
        chunk_id="parent-1",
        doc_id="doc-1",
        source_path="papers/demo.pdf",
        text="parent text",
    )
    child_chunk = FakePayloadChunk(
        chunk_id="child-1",
        doc_id="doc-1",
        source_path="papers/demo.pdf",
        text="child text",
    )

    parent_payload = qdrant_payload_factories.build_paper_payload_factory(
        qdrant_payload_factories.PaperPayloadFactoryRequest(
            level="parent",
            target_tokens=900,
            parent_target_tokens=1800,
        )
    )
    child_payload = qdrant_payload_factories.build_paper_payload_factory(
        qdrant_payload_factories.PaperPayloadFactoryRequest(
            level="child",
            target_tokens=900,
            parent_target_tokens=1800,
            resolve_parent_chunk_id=lambda chunk: f"parent-for-{chunk.chunk_id}",
        )
    )

    assert parent_payload(parent_chunk) == {
        "doc_id": "doc-1",
        "source_path": "papers/demo.pdf",
        "text": "parent text",
        "page_start": 1,
        "page_end": 1,
        "doc_type": "paper",
        "path": "papers/demo.pdf",
        "chunk_level": "parent",
        "chunk_target_tokens": 1800,
        "parent_chunk_id": "parent-1",
    }
    assert child_payload(child_chunk) == {
        "doc_id": "doc-1",
        "source_path": "papers/demo.pdf",
        "text": "child text",
        "page_start": 1,
        "page_end": 1,
        "doc_type": "paper",
        "path": "papers/demo.pdf",
        "chunk_level": "child",
        "chunk_target_tokens": 900,
        "parent_chunk_id": "parent-for-child-1",
    }


def test_image_payload_factory_request_builds_image_payload() -> None:
    """Build image payloads from one typed factory request object."""
    chunk = FakePayloadChunk(
        chunk_id="image-1",
        doc_id="doc-1",
        source_path="images/demo.jpg",
        text="ocr text",
    )

    payload = qdrant_payload_factories.build_image_payload_factory(
        qdrant_payload_factories.ImagePayloadFactoryRequest(
            image_url="images/demo.jpg",
            width=640,
            height=480,
            image_format="JPEG",
        )
    )(chunk)

    assert payload == {
        "doc_id": "doc-1",
        "source_path": "images/demo.jpg",
        "text": "ocr text",
        "page_start": 1,
        "page_end": 1,
        "doc_type": "image",
        "path": "images/demo.jpg",
        "image_url": "images/demo.jpg",
        "width": 640,
        "height": 480,
        "format": "JPEG",
    }


def test_code_payload_factory_builds_symbol_metadata() -> None:
    """Build code payloads with the split module and symbol identity."""

    chunk = FakeCodePayloadChunk(
        chunk_id="code-1",
        doc_id="doc-1",
        source_path="mcp/src/ihv/example.py",
        text="def run(): ...",
        title="ihv.example.run",
    )

    payload = qdrant_payload_factories.build_code_payload_factory()(chunk)

    assert payload == {
        "doc_id": "doc-1",
        "source_path": "mcp/src/ihv/example.py",
        "text": "def run(): ...",
        "page_start": 1,
        "page_end": 1,
        "title": "ihv.example.run",
        "doc_type": "code",
        "path": "mcp/src/ihv/example.py",
        "module": "ihv.example",
        "symbol_name": "run",
        "line_start": 1,
        "line_end": 1,
    }


def test_video_payload_factory_request_builds_video_payload() -> None:
    """Build video payloads from one typed factory request object."""
    chunk = FakePayloadChunk(
        chunk_id="video-1",
        doc_id="doc-1",
        source_path="videos/clip.mp4",
        text="transcript text",
    )

    payload = qdrant_payload_factories.build_video_payload_factory(
        qdrant_payload_factories.VideoPayloadFactoryRequest(video_url="videos/clip.mp4")
    )(chunk)

    assert payload == {
        "doc_id": "doc-1",
        "source_path": "videos/clip.mp4",
        "text": "transcript text",
        "page_start": 1,
        "page_end": 1,
        "doc_type": "video",
        "path": "videos/clip.mp4",
        "video_url": "videos/clip.mp4",
    }


def test_qdrant_payload_owners_have_direct_surfaces() -> None:
    """Keep shared serialization separate from modality factory policy."""

    assert qdrant_payloads.__all__ == ["ChunkPayloadRequest", "build_chunk_payload"]
    assert qdrant_payload_factories.__all__ == [
        "ImagePayloadFactoryRequest",
        "PaperPayloadFactoryRequest",
        "VideoPayloadFactoryRequest",
        "build_code_payload_factory",
        "build_image_payload_factory",
        "build_paper_payload_factory",
        "build_video_payload_factory",
    ]
    for moved_name in qdrant_payload_factories.__all__:
        assert moved_name not in qdrant_payloads.__dict__
    assert "ChunkPayloadRequest" not in qdrant_payload_factories.__dict__
    assert "build_chunk_payload" not in qdrant_payload_factories.__dict__
