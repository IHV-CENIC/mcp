"""Regression coverage for direct MCP chunk source and record owners."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

from ihv import (
    artifact_chunking,
    chunk_pages,
    chunk_records,
    chunk_source,
    indexing_runtime,
    page_chunking,
    paper_indexer,
)
from ihv.chunk_models import (
    CodeSymbolRecord,
    ImageTextChunk,
    PageRecord,
    VideoTextSegment,
)
from common.values import time_helpers
from ingestion.sorter.scan import inventory as scan_inventory


def test_chunk_source_prepares_stable_identity_and_display_metadata() -> None:
    """Normalize one source once and preserve deterministic IDs and ordering."""

    context = chunk_source.prepare_chunk_document(r".\docs\paper.pdf")
    prepared = chunk_source.prepare_source_chunk_items(
        [
            PageRecord(source_path="docs/paper.pdf", page_number=2, text="second"),
            PageRecord(source_path="docs/paper.pdf", page_number=1, text="first"),
        ],
        get_source_path=lambda page: page.source_path,
        sort_key=lambda page: page.page_number,
    )

    assert context == chunk_source.prepare_chunk_document("docs/paper.pdf")
    assert context.source_path == "docs/paper.pdf"
    assert prepared is not None
    pages, prepared_context = prepared
    assert [page.page_number for page in pages] == [1, 2]
    assert prepared_context == context
    assert chunk_source.title_from_source_path(context.source_path) == "paper.pdf"
    assert chunk_source.chunk_id_for_document(
        context.doc_id,
        kind="code",
        chunk_index=0,
    ) != chunk_source.chunk_id_for_document(
        context.doc_id,
        kind="video",
        chunk_index=0,
    )


def test_indexing_and_sorter_mtimes_use_the_repository_time_owner() -> None:
    """Share filesystem timestamp conversion without changing persisted ISO output."""

    assert chunk_pages._format_file_mtime_utc is time_helpers.format_file_mtime_utc
    assert indexing_runtime._format_file_mtime_utc is time_helpers.format_file_mtime_utc
    assert scan_inventory._format_file_mtime_utc is time_helpers.format_file_mtime_utc
    assert "iso_utc_from_mtime" not in chunk_source.__dict__


def test_chunk_records_build_exact_ordered_envelopes() -> None:
    """Build canonical records without restoring source identity in the record owner."""

    context = chunk_source.prepare_chunk_document("docs/paper.pdf")
    records = chunk_records.build_chunk_records_for_document(
        ["first", "second"],
        context=context,
        last_modified="2026-08-13T00:00:00+00:00",
        chunk_id_kind="paper",
        build_fields=lambda text: chunk_records.ChunkRecordFields(
            title="Paper",
            text=text,
        ),
    )

    assert [record.chunk_index for record in records] == [0, 1]
    assert [record.text for record in records] == ["first", "second"]
    assert all(record.doc_id == context.doc_id for record in records)
    assert records[0].chunk_id == chunk_source.chunk_id_for_document(
        context.doc_id,
        kind="paper",
        chunk_index=0,
    )
    assert records[0].source_path == "docs/paper.pdf"
    assert records[0].last_modified == "2026-08-13T00:00:00+00:00"
    assert (records[0].authors, records[0].page_start, records[0].page_end) == (
        None,
        1,
        1,
    )


def test_paper_code_image_and_video_chunkers_preserve_record_fields() -> None:
    """Keep every modality on the same canonical record contract after the split."""

    modified = "2026-08-13T00:00:00+00:00"
    paper = page_chunking.chunk_pages(
        [PageRecord(source_path="papers/demo.pdf", page_number=3, text="paper text")],
        target_tokens=20,
        overlap_tokens=0,
        title="Demo Paper",
        last_modified=modified,
    )[0]
    code = artifact_chunking.chunk_code_symbols(
        [
            CodeSymbolRecord(
                source_path="src/demo.py",
                language="python",
                module="src.demo",
                symbol_name="run",
                symbol_type="function",
                line_start=4,
                line_end=7,
                text="def run(): pass",
            )
        ],
        last_modified=modified,
    )[0]
    image = artifact_chunking.chunk_images(
        [
            ImageTextChunk(
                source_path="images/demo.jpg",
                text="image text",
                width=640,
                height=480,
                format="JPEG",
            )
        ],
        last_modified=modified,
    )[0]
    video = artifact_chunking.chunk_video_segments(
        [
            VideoTextSegment(
                source_path="videos/demo.mp4",
                t_start=1.0,
                t_end=2.0,
                text="first segment",
            ),
            VideoTextSegment(
                source_path="videos/demo.mp4",
                t_start=3.0,
                t_end=4.0,
                text="second segment",
            ),
        ],
        last_modified=modified,
        target_tokens=20,
        overlap_tokens=0,
    )[0]

    assert (paper.title, paper.text, paper.page_start, paper.page_end) == (
        "Demo Paper",
        "paper text",
        3,
        3,
    )
    assert (code.title, code.language, code.page_start, code.page_end) == (
        "src.demo.run",
        "python",
        4,
        7,
    )
    assert (image.title, image.text) == ("demo.jpg", "image text")
    assert (video.title, video.text, video.t_start, video.t_end) == (
        "demo.mp4",
        "first segment\n\nsecond segment",
        1.0,
        4.0,
    )
    modified_values = {
        paper.last_modified,
        code.last_modified,
        image.last_modified,
        video.last_modified,
    }
    assert modified_values == {modified}


def test_chunk_consumers_use_only_direct_source_and_record_owners() -> None:
    """Keep the retired aggregate and unused public ID helpers absent."""

    assert find_spec("ihv.chunk_utils") is None
    assert chunk_source.__all__ == [
        "ChunkDocumentContext",
        "chunk_id_for_document",
        "prepare_chunk_document",
        "prepare_source_chunk_items",
        "title_from_source_path",
    ]
    assert chunk_records.__all__ == [
        "ChunkRecordFields",
        "build_chunk_records_for_document",
    ]
    assert not hasattr(chunk_records, "build_chunk_record")
    for retired_name in (
        "chunk_id_for_doc",
        "chunk_id_for_doc_kind",
        "doc_id_for_source_path",
        "normalize_source_path",
    ):
        assert retired_name not in chunk_source.__dict__
    assert "ChunkDocumentContext" not in chunk_records.__dict__
    record_source = Path(chunk_records.__file__).read_text(encoding="utf-8")
    assert "def build_chunk_record(" not in record_source
    assert "dict[str, Any]" not in record_source

    for consumer in (
        artifact_chunking,
        chunk_pages,
        indexing_runtime,
        page_chunking,
        paper_indexer,
    ):
        source = Path(consumer.__file__).read_text(encoding="utf-8")
        assert "ihv.chunk_utils" not in source
