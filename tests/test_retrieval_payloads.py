"""Regression tests for normalized retrieval payload fields."""

from __future__ import annotations

from ihv import retrieval_payloads
from ihv.retrieval_payloads import normalize_payload_fields, payload_result_url


def test_payload_owner_exposes_only_normalization_contracts() -> None:
    """Keep the direct payload owner limited to normalized fields and result URLs."""
    assert retrieval_payloads.__all__ == [
        "RetrievalPayloadFields",
        "normalize_payload_fields",
        "payload_result_url",
    ]


def test_payload_normalization_and_url_keep_fallback_order() -> None:
    """Normalize payload fields while preserving title and URL fallback order."""
    fields = normalize_payload_fields(
        {
            "source_path": "docs/example.md",
            "text": "indexed text",
            "parent_chunk_id": 42,
        }
    )

    assert fields.source_path == "docs/example.md"
    assert fields.title == "docs/example.md"
    assert fields.text == "indexed text"
    assert fields.parent_id == "42"
    assert payload_result_url({}, source_path=fields.source_path) == "docs/example.md"

    fallback_fields = normalize_payload_fields({"text": "child"}, title_fallback="chunk-7")
    assert fallback_fields.title == "chunk-7"
    assert payload_result_url({}, source_path="", fallback="chunk-7") == "chunk-7"
