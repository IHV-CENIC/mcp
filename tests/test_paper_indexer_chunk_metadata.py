"""Preserve shared document metadata and hierarchical chunk sequencing."""

from pathlib import Path
from typing import Any

import pytest

from ihv import paper_indexer
from ihv.chunk_models import PageRecord
from ihv.indexing_runtime import IndexerRunSettings
from ihv.pdf_extract import PdfDocumentMeta, PdfPageText


@pytest.mark.parametrize("parent_target", [None, 0, -1, 1800])
@pytest.mark.parametrize("title", [None, "Recorded title"])
def test_paper_levels_share_metadata_and_preserve_upsert_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parent_target: int | None,
    title: str | None,
) -> None:
    """Keep document metadata identical while enabling only positive parent windows."""

    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-test")
    metadata = PdfDocumentMeta(
        source_path=str(pdf), title=title, authors=["Author"], year=2026, language="en"
    )
    monkeypatch.setattr(paper_indexer, "extract_pdf_metadata", lambda _path: metadata)
    monkeypatch.setattr(
        paper_indexer,
        "extract_pdf_pages",
        lambda _path: [PdfPageText(source_path=str(pdf), page_number=1, text="Paper text")],
    )
    calls: list[tuple[list[PageRecord], dict[str, Any]]] = []

    def chunks(pages: list[PageRecord], **kwargs: Any) -> list[Any]:
        calls.append((pages, kwargs))
        return []

    monkeypatch.setattr(paper_indexer, "chunk_pages", chunks)
    upserts: list[tuple[str, Any]] = []
    batch_state = object()
    result = object()

    def parent_upsert(request: Any) -> tuple[None, object]:
        upserts.append(("parent", request))
        return None, batch_state

    def child_upsert(request: Any) -> object:
        upserts.append(("child", request))
        return result

    monkeypatch.setattr(
        paper_indexer.indexing_upsert, "upsert_processed_chunks", parent_upsert
    )
    monkeypatch.setattr(
        paper_indexer.indexing_upsert, "upsert_processed_chunk_result", child_upsert
    )

    def run(request: Any) -> dict[str, object]:
        assert request.process_path(object(), pdf, "papers/sample.pdf", "mtime") is result
        return {"tested": True}

    monkeypatch.setattr(paper_indexer, "run_indexer", run)
    run_settings = IndexerRunSettings(
        root_dir=tmp_path,
        state_path=tmp_path / "state.json",
        qdrant_url="http://unused",
        collection="papers",
        embedding_model="unused",
    )
    assert paper_indexer.index_papers(
        paper_indexer.PaperIndexRequest(
            run=run_settings,
            target_tokens=900,
            overlap_tokens=150,
            parent_target_tokens=parent_target,
            parent_overlap_tokens=75,
        )
    ) == {"tested": True}
    expected_levels = [("child", 900, 150)]
    if parent_target is not None and parent_target > 0:
        expected_levels.append(("parent", parent_target, 75))
    assert len(calls) == len(expected_levels)
    for (pages, arguments), (level, target, overlap) in zip(calls, expected_levels):
        assert pages is calls[0][0]
        assert pages == [PageRecord(str(pdf), 1, "Paper text", title, ["Author"], 2026, "en")]
        assert arguments == {
            "target_tokens": target,
            "overlap_tokens": overlap,
            "title": title or "sample.pdf",
            "authors": ["Author"],
            "year": 2026,
            "language": "en",
            "last_modified": "mtime",
            "chunk_id_kind": level,
        }
    assert [level for level, _ in upserts] == ["parent", "child"]
    assert upserts[1][1].upsert_state is batch_state
    assert upserts[1][1].extra_fields == {"parent_chunks": 0}
    assert all(request.collection == "papers" for _, request in upserts)
