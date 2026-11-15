"""Regression tests for shared retrieval result formatting helpers."""

from __future__ import annotations

import json

from ihv.result_formatting import build_mcp_fetch_response, build_mcp_search_response


def decode_mcp_text(payload: list[dict[str, str]]) -> dict[str, object]:
    """Decode the single text item returned by MCP formatting helpers."""
    assert len(payload) == 1
    assert payload[0]["type"] == "text"
    decoded = json.loads(payload[0]["text"])
    assert isinstance(decoded, dict)
    return decoded


def test_build_mcp_search_response_wraps_search_results() -> None:
    """Build the MCP search envelope without server-closure formatting code."""
    payload = build_mcp_search_response(
        [{"id": "chunk-1", "title": "Soil", "url": "docs/soil.md"}]
    )

    assert decode_mcp_text(payload) == {
        "results": [{"id": "chunk-1", "title": "Soil", "url": "docs/soil.md"}]
    }


def test_build_mcp_fetch_response_keeps_metadata_defaults_and_unicode() -> None:
    """Apply MCP fetch metadata defaults through the shared response builder."""
    payload = build_mcp_fetch_response(
        {
            "id": "chunk-1",
            "title": "Café sensors",
            "text": "moisture",
            "url": "docs/sensors.md",
            "metadata": {"source_path": "docs/sensors.md"},
        },
        chunk_id="chunk-1",
    )

    assert "Café sensors" in payload[0]["text"]
    assert decode_mcp_text(payload) == {
        "id": "chunk-1",
        "title": "Café sensors",
        "text": "moisture",
        "url": "docs/sensors.md",
        "metadata": {
            "source_path": "docs/sensors.md",
            "source": "qdrant",
            "tool": "fetch",
            "untrusted": True,
        },
    }


def test_build_mcp_fetch_response_shapes_missing_result() -> None:
    """Build the MCP not-found payload without the server fetch closure."""
    assert decode_mcp_text(build_mcp_fetch_response(None, chunk_id=" missing ")) == {
        "id": "missing",
        "title": "",
        "text": "",
        "url": "",
        "metadata": {"error": "not_found"},
    }
