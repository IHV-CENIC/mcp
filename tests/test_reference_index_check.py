"""Exercise the CPU-only reference checkpoint command through its CLI."""

from __future__ import annotations

import json

import pytest

from ihv import check_reference_index, indexing_runtime
from ihv.indexing_state import build_index_config


def _unexpected(*_args: object, **_kwargs: object) -> None:
    pytest.fail("The check must not initialize clients or save the checkpoint.")


def test_reference_check_reuses_matching_paths_and_leaves_checkpoint_untouched(
    tmp_path, monkeypatch, capsys
) -> None:
    """Use the writer's discovery and skip rule without opening a client."""
    papers = tmp_path / "papers"
    papers.mkdir()
    matched, changed, failed, missing = [
        papers / f"{name}.PDF" for name in ("matched", "changed", "failed", "missing")
    ]
    hidden = papers / ".hidden.pdf"
    for source in (matched, changed, failed, missing, hidden):
        source.touch()
    stamp = indexing_runtime._format_file_mtime_utc(matched.stat().st_mtime)
    failed_stamp = indexing_runtime._format_file_mtime_utc(failed.stat().st_mtime)
    config = build_index_config(
        chunk_schema_version=2,
        embedding_model="BAAI/bge-base-en-v1.5",
        extra_fields={
            "target_tokens": 300,
            "overlap_tokens": 50,
            "parent_target_tokens": 0,
            "parent_overlap_tokens": 0,
        },
    )
    state = tmp_path / "state.json"
    state.write_text(
        json.dumps(
            {
                "index_config": config,
                "docs": {
                    str(matched): {"mtime": stamp},
                    str(changed): {"mtime": "2020-01-01T00:00:00+00:00"},
                    str(failed): {"mtime": failed_stamp, "error": "parse failure"},
                },
            }
        )
    )
    original = state.read_bytes()
    for name in ("create_text_embedder", "save_state"):
        monkeypatch.setattr(indexing_runtime, name, _unexpected)
    monkeypatch.setattr(indexing_runtime.qdrant_transport, "build_qdrant_client", _unexpected)
    args = [
        "--papers-dir",
        str(papers),
        "--state",
        str(state),
        "--target-tokens",
        "300",
        "--overlap-tokens",
        "50",
    ]
    assert check_reference_index.main(args) == 0
    assert json.loads(capsys.readouterr().out) == {
        "pdfs": 4,
        "reusable": 1,
        "to_index": 3,
        "checkpoint_errors": 1,
        "config_matches": True,
        "needs_indexing": True,
    }
    assert state.read_bytes() == original


def test_reference_check_requires_initial_index_and_rejects_missing_inputs(
    tmp_path, capsys
) -> None:
    """Treat a missing checkpoint as work and a missing source as an error."""
    state = tmp_path / "state.json"
    args = ["--papers-dir", str(tmp_path), "--state", str(state)]
    (tmp_path / "document.pdf").touch()
    assert check_reference_index.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["to_index"] == 1 and result["needs_indexing"]
    assert not state.exists()
    with pytest.raises(SystemExit, match="2"):
        check_reference_index.main([*args, "--papers-dir", str(tmp_path / "absent")])
    with pytest.raises(SystemExit, match="2"):
        check_reference_index.main([*args, "--max-files", "1"])


@pytest.mark.parametrize(
    ("extra_args", "config_matches", "to_index", "needs_indexing", "orphan_error"),
    [
        ([], True, 0, False, False),
        ([], True, 0, False, True),
        (["--overlap-tokens", "51"], False, 1, True, False),
        (["--force"], True, 1, True, False),
        (["--recreate-collection"], True, 0, True, False),
    ],
)
def test_reference_check_respects_indexing_policy(
    tmp_path, capsys, extra_args, config_matches, to_index, needs_indexing, orphan_error
) -> None:
    """Release the unchanged case only when the writer can reuse its checkpoint."""
    paper = tmp_path / "document.pdf"
    paper.touch()
    checkpoint = tmp_path / "state.json"
    docs = {
        str(paper): {"mtime": indexing_runtime._format_file_mtime_utc(paper.stat().st_mtime)}
    }
    if orphan_error:
        docs[str(tmp_path / "removed.pdf")] = {"error": "parse failure"}
    checkpoint.write_text(
        json.dumps(
            {
                "index_config": build_index_config(
                    chunk_schema_version=2,
                    embedding_model="BAAI/bge-base-en-v1.5",
                    extra_fields={
                        "target_tokens": 300,
                        "overlap_tokens": 50,
                        "parent_target_tokens": 1200,
                        "parent_overlap_tokens": 150,
                    },
                ),
                "docs": docs,
            }
        )
    )
    assert (
        check_reference_index.main(
            [
                "--papers-dir",
                str(tmp_path),
                "--state",
                str(checkpoint),
                "--target-tokens",
                "300",
                "--overlap-tokens",
                "50",
                "--parent-target-tokens",
                "1200",
                "--parent-overlap-tokens",
                "150",
                *extra_args,
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result == {
        "pdfs": 1,
        "reusable": 1 - to_index,
        "to_index": to_index,
        "checkpoint_errors": int(orphan_error),
        "config_matches": config_matches,
        "needs_indexing": needs_indexing,
    }
