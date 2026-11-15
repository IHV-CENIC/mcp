"""Regression tests for the direct MCP HTTP request-processing owner."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path

from starlette.responses import Response

from ihv.mcp_server_http_requests import (
    build_http_fetch_response,
    build_http_search_response,
    coerce_top_k,
    parse_http_request_fields,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class FakeRequest:
    """Minimal request shape consumed by the HTTP parsing helpers."""

    method: str
    query_params: dict[str, object] = field(default_factory=dict)
    json_body: object = field(default_factory=dict)

    async def json(self) -> object:
        """Return the configured JSON body."""
        return self.json_body


def parse_fields(request: FakeRequest, *fields: str) -> dict[str, object | None]:
    """Run the async field parser from a synchronous unit test."""
    return asyncio.run(parse_http_request_fields(request, fields=fields))


def response_json(response: Response) -> object:
    """Decode a Starlette JSON response body for assertions."""
    return json.loads(response.body.decode("utf-8"))


def test_parse_http_request_fields_uses_canonical_get_fields_only() -> None:
    """Read canonical GET fields without mapping the removed ``q`` alias."""
    parsed = parse_fields(
        FakeRequest(
            method="GET",
            query_params={"q": "alias", "query": "canonical", "top_k": "4"},
        ),
        "query",
        "top_k",
    )

    assert parsed == {"query": "canonical", "top_k": "4"}
    assert (
        parse_fields(FakeRequest(method="GET", query_params={"q": "alias"}), "query")["query"]
        is None
    )


def test_parse_http_request_fields_uses_canonical_post_fields_only() -> None:
    """Read canonical POST fields without mapping the removed ``text`` alias."""
    parsed = parse_fields(
        FakeRequest(
            method="POST",
            json_body={"text": "alias", "query": "canonical", "top_k": 2},
        ),
        "query",
        "top_k",
    )

    assert parsed == {"query": "canonical", "top_k": 2}
    assert (
        parse_fields(FakeRequest(method="POST", json_body={"text": "alias"}), "query")["query"]
        is None
    )


def test_coerce_top_k_keeps_default_for_missing_or_invalid_values() -> None:
    """Keep HTTP result-count parsing explicit after parser simplification."""
    assert coerce_top_k("5") == 5
    assert coerce_top_k(None) == 8
    assert coerce_top_k("bad") == 8


def test_build_http_search_response_uses_parsed_query_and_top_k() -> None:
    """Build the HTTP search JSON payload without route-local response closures."""
    calls: list[tuple[str, int]] = []

    def search_results(query: str, top_k: int) -> list[dict[str, str]]:
        calls.append((query, top_k))
        return [{"id": "chunk-1", "title": "Soil", "url": "file://soil.md"}]

    response = build_http_search_response(
        {"query": "soil moisture", "top_k": "3"},
        search_results=search_results,
    )

    assert response.status_code == 200
    assert response_json(response) == {
        "results": [{"id": "chunk-1", "title": "Soil", "url": "file://soil.md"}]
    }
    assert calls == [("soil moisture", 3)]


def test_build_http_fetch_response_returns_existing_result() -> None:
    """Return the fetched HTTP payload directly when a chunk exists."""

    def fetch_result(chunk_id: str) -> dict[str, object] | None:
        assert chunk_id == "chunk-1"
        return {"id": "chunk-1", "text": "payload"}

    response = build_http_fetch_response(
        {"id": "chunk-1"},
        fetch_result=fetch_result,
    )

    assert response.status_code == 200
    assert response_json(response) == {"id": "chunk-1", "text": "payload"}


def test_build_http_fetch_response_returns_not_found_payload() -> None:
    """Return the HTTP not-found payload when no chunk exists."""
    response = build_http_fetch_response(
        {"id": " missing "},
        fetch_result=lambda _chunk_id: None,
    )

    assert response.status_code == 200
    assert response_json(response) == {"error": "not_found", "id": "missing"}


def test_http_route_registration_delegates_request_processing() -> None:
    """Keep parsing and response-shaping helpers out of the route registration owner."""
    routes_source = (REPO_ROOT / "src/ihv/mcp_server_http.py").read_text(encoding="utf-8")
    requests_source = (REPO_ROOT / "src/ihv/mcp_server_http_requests.py").read_text(
        encoding="utf-8"
    )

    assert "from ihv.mcp_server_http_requests import (" in routes_source
    assert "def coerce_top_k(" not in routes_source
    assert "async def parse_http_request_fields(" not in routes_source
    assert "def register_http_routes(" not in requests_source
