"""Exercise the CPU-only decision through the reference preflight command."""

from __future__ import annotations

from datetime import UTC, datetime
import json
from types import SimpleNamespace

import pytest
from qdrant_client.http.models import CollectionStatus, PayloadSchemaType

from ihv import reference_ingest_preflight


def _unexpected(*_args, **_kwargs):
    pytest.fail("The preflight must not open Qdrant for a different source or checkpoint.")


@pytest.fixture
def staged(tmp_path):
    """Return the known no-op source, checkpoint and combined report."""
    source = tmp_path / "papers"
    source.mkdir()
    pdf = source / "field paper.pdf"
    pdf.touch()
    checkpoint = tmp_path / "state.json"
    checkpoint.write_text(
        json.dumps(
            {
                "index_config": {
                    "chunk_schema_version": 2,
                    "embedding_model": "BAAI/bge-base-en-v1.5",
                    "target_tokens": 300,
                    "overlap_tokens": 50,
                    "parent_target_tokens": 1200,
                    "parent_overlap_tokens": 150,
                },
                "docs": {
                    str(pdf): {
                        "mtime": datetime.fromtimestamp(pdf.stat().st_mtime, UTC).isoformat()
                    }
                },
            }
        )
    )
    report = tmp_path / "sync-report.txt"
    report.write_text("= field paper.pdf\n")
    args = [
        "--papers-dir",
        str(source),
        "--state",
        str(checkpoint),
        "--sync-report",
        str(report),
        "--target-tokens",
        "300",
        "--overlap-tokens",
        "50",
        "--parent-target-tokens",
        "1200",
        "--parent-overlap-tokens",
        "150",
    ]
    return source, report, checkpoint, args


def test_preflight_skips_only_when_staged_files_and_keyword_indexes_match(
    staged, monkeypatch, capsys
):
    _, _, checkpoint, args = staged
    before = checkpoint.read_bytes()
    calls = []
    collection = SimpleNamespace(
        status=CollectionStatus.GREEN,
        payload_schema={
            key: SimpleNamespace(data_type=PayloadSchemaType.KEYWORD)
            for key in ("chunk_level", "doc_id")
        },
    )
    client = SimpleNamespace(
        get_collection=lambda name: calls.append(name) or collection,
        close=lambda: calls.append("closed"),
    )
    monkeypatch.setattr(
        reference_ingest_preflight, "build_qdrant_client", lambda **_kw: client
    )
    assert reference_ingest_preflight.main(args) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "skip"
    assert calls == ["ihv_chunks", "closed"]
    assert before == checkpoint.read_bytes()
    collection.payload_schema.pop("doc_id")
    with pytest.raises(SystemExit, match="2"):
        reference_ingest_preflight.main(args)
    assert "keyword index" in capsys.readouterr().err


def test_preflight_writes_the_action_file_for_the_coordinator(
    staged, monkeypatch, capsys, tmp_path
):
    _, report, _, args = staged
    report.write_text("+ field paper.pdf\n")
    monkeypatch.setattr(reference_ingest_preflight, "build_qdrant_client", _unexpected)
    action_file = tmp_path / "action" / "action.json"
    action_file.parent.mkdir()
    assert reference_ingest_preflight.main([*args, "--output", str(action_file)]) == 0
    written = json.loads(action_file.read_text())
    assert written == json.loads(capsys.readouterr().out)
    assert written == {"action": "index", "reason": "source changes"}


@pytest.mark.parametrize("marker", ["+", "-", "*"])
def test_preflight_requests_existing_writer_on_any_source_change(
    staged, monkeypatch, capsys, marker
):
    _, report, checkpoint, args = staged
    report.write_text(f"{marker} field paper.pdf\n")
    checkpoint.unlink()
    monkeypatch.setattr(reference_ingest_preflight, "build_qdrant_client", _unexpected)
    assert reference_ingest_preflight.main(args) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "index"


@pytest.mark.parametrize("report_body", ["", "! field paper.pdf\n", "= missing.pdf\n"])
def test_preflight_rejects_incomplete_or_mismatched_source_evidence(
    staged, monkeypatch, report_body
):
    _, report, _, args = staged
    report.write_text(report_body)
    monkeypatch.setattr(reference_ingest_preflight, "build_qdrant_client", _unexpected)
    with pytest.raises(SystemExit, match="2"):
        reference_ingest_preflight.main(args)


def test_preflight_routes_missing_checkpoint_and_rejects_orphan_errors(
    staged, monkeypatch, capsys
):
    _, _, checkpoint, args = staged
    monkeypatch.setattr(reference_ingest_preflight, "build_qdrant_client", _unexpected)
    state_text = checkpoint.read_text()
    checkpoint.unlink()
    assert reference_ingest_preflight.main(args) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "index"
    state = json.loads(state_text)
    state["docs"]["/missing.pdf"] = {"error": "bad document"}
    checkpoint.write_text(json.dumps(state))
    with pytest.raises(SystemExit, match="2"):
        reference_ingest_preflight.main(args)
    assert "checkpoint" in capsys.readouterr().err
