"""Shared search and fetch result shaping helpers for retrieval transports."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


def format_search_result(*, chunk_id: str, title: str, url: str) -> dict[str, str]:
    """Build the lightweight search result shape returned by retrieval flows."""
    return {"id": str(chunk_id), "title": str(title), "url": str(url)}


def format_search_response(results: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    """Wrap search results in the shared response envelope."""
    return {"results": list(results)}


def format_fetch_result(
    *,
    chunk_id: str,
    title: Any,
    url: Any,
    source_path: str,
    page_start: Any,
    page_end: Any,
    text: Any,
) -> dict[str, Any]:
    """Build the shared fetch payload returned by the retrieval runtime."""
    return {
        "id": chunk_id,
        "title": title,
        "url": url,
        "metadata": {
            "source_path": source_path,
            "page_start": page_start,
            "page_end": page_end,
        },
        "text": text,
    }


def format_missing_fetch_http_error(chunk_id: str) -> dict[str, str]:
    """Build the HTTP fetch payload used when a chunk cannot be found."""
    return {"error": "not_found", "id": (chunk_id or "").strip()}


def format_missing_fetch_mcp_result(chunk_id: str) -> dict[str, Any]:
    """Build the MCP fetch payload used when a chunk cannot be found."""
    return {
        "id": (chunk_id or "").strip(),
        "title": "",
        "text": "",
        "url": "",
        "metadata": {"error": "not_found"},
    }


def format_mcp_fetch_result(
    result: Mapping[str, Any] | None,
    *,
    chunk_id: str,
) -> dict[str, Any]:
    """Build the MCP fetch payload, including the existing metadata defaults."""
    if result is None:
        return format_missing_fetch_mcp_result(chunk_id)

    metadata = dict(result.get("metadata") or {})
    metadata.setdefault("untrusted", True)
    metadata.setdefault("source", "qdrant")
    metadata.setdefault("tool", "fetch")
    return {
        "id": result.get("id", ""),
        "title": result.get("title", ""),
        "text": result.get("text", ""),
        "url": result.get("url", ""),
        "metadata": metadata,
    }


def build_mcp_text_result(
    payload: Mapping[str, Any],
    *,
    ensure_ascii: bool,
) -> list[dict[str, str]]:
    """Wrap a payload in the MCP text-content envelope."""
    return [{"type": "text", "text": json.dumps(dict(payload), ensure_ascii=ensure_ascii)}]


def build_mcp_search_response(results: list[dict[str, str]]) -> list[dict[str, str]]:
    """Build the MCP search response payload."""
    return build_mcp_text_result(format_search_response(results), ensure_ascii=True)


def build_mcp_fetch_response(
    result: Mapping[str, Any] | None,
    *,
    chunk_id: str,
) -> list[dict[str, str]]:
    """Build the MCP fetch response payload."""
    return build_mcp_text_result(
        format_mcp_fetch_result(result, chunk_id=chunk_id),
        ensure_ascii=False,
    )


__all__ = [
    "build_mcp_fetch_response",
    "build_mcp_search_response",
    "build_mcp_text_result",
    "format_fetch_result",
    "format_mcp_fetch_result",
    "format_missing_fetch_http_error",
    "format_missing_fetch_mcp_result",
    "format_search_response",
    "format_search_result",
]
