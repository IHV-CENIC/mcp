"""Tests for shared JSONL object-record helpers."""

from __future__ import annotations

import pytest

from ihv.jsonl_records import iter_jsonl_records, load_jsonl_records


def test_load_jsonl_records_skips_blank_lines(tmp_path) -> None:
    """Load JSON object records while ignoring empty JSONL rows."""
    records_path = tmp_path / "records.jsonl"
    records_path.write_text(
        '{"id": "first", "value": 1}\n\n  \n{"id": "second", "value": 2}\n',
        encoding="utf-8",
    )

    records = load_jsonl_records(records_path)

    assert records == [
        {"id": "first", "value": 1},
        {"id": "second", "value": 2},
    ]


def test_iter_jsonl_records_rejects_non_object_records(tmp_path) -> None:
    """Fail early when a JSONL row is not an object record."""
    records_path = tmp_path / "records.jsonl"
    records_path.write_text('{"id": "first"}\n["not", "an", "object"]\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"records\.jsonl:2"):
        list(iter_jsonl_records(records_path))
