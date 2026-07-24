"""Process authenticated MCP HTTP search and fetch requests.

This module owns transport-neutral request field parsing, authorization, and
JSON response shaping for the HTTP wrappers. Route registration remains in
:mod:`ihv.mcp_server_http`, which binds these operations to FastMCP.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ihv.mcp_server_auth import MCPRequestAuthorizer
from ihv.result_formatting import format_missing_fetch_http_error, format_search_response

HTTP_SEARCH_TOP_K_DEFAULT = 8
SearchResultsCallback = Callable[[str, int], list[dict[str, str]]]
FetchResultCallback = Callable[[str], dict[str, Any] | None]


async def load_request_json(request: Request) -> dict[str, object]:
    """Return a mapping JSON body, treating malformed or scalar bodies as empty.

    Args:
        request: Incoming Starlette request with an optional JSON body.

    Returns:
        Parsed JSON mapping, or an empty mapping when parsing fails or the body
        is not a JSON object.
    """
    try:
        body = await request.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


def coerce_top_k(top_k_raw: object, *, default: int = HTTP_SEARCH_TOP_K_DEFAULT) -> int:
    """Parse the HTTP ``top_k`` parameter using the route's fallback behavior.

    Args:
        top_k_raw: Raw ``top_k`` value from query params or JSON payload.
        default: Fallback value to use when parsing fails or the field is missing.

    Returns:
        Parsed integer ``top_k`` value, or ``default`` when the input is absent or invalid.
    """
    try:
        if top_k_raw is None:
            return default
        return int(f"{top_k_raw}")
    except Exception:
        return default


async def parse_http_request_fields(
    request: Request,
    *,
    fields: tuple[str, ...],
) -> dict[str, object | None]:
    """Parse configured fields from either query params or a JSON request body.

    Args:
        request: Incoming HTTP request.
        fields: Canonical field names to read from query params or JSON body.

    Returns:
        Parsed field mapping keyed by canonical field name.
    """
    if request.method == "GET":
        source: Mapping[str, object] = request.query_params
    else:
        source = await load_request_json(request)

    return {field_name: source.get(field_name) for field_name in fields}


async def handle_http_request(
    request: Request,
    *,
    request_authorizer: MCPRequestAuthorizer,
    fields: tuple[str, ...],
    processor: Callable[[dict[str, object | None]], Response],
) -> Response:
    """Authorize a request, parse its fields, and render a response.

    Args:
        request: Incoming HTTP request to process.
        request_authorizer: Request authorizer used for the route.
        fields: Canonical field names to read from query params or JSON body.
        processor: Callback that turns parsed fields into a response.

    Returns:
        The authorization error response or the processor's response.
    """
    auth_error = require_http_auth(request, request_authorizer=request_authorizer)
    if auth_error:
        return auth_error
    parsed = await parse_http_request_fields(
        request,
        fields=fields,
    )
    return processor(parsed)


def build_http_search_response(
    parsed: dict[str, object | None],
    *,
    search_results: SearchResultsCallback,
) -> Response:
    """Run an HTTP search request and return JSON results.

    Args:
        parsed: Parsed HTTP request fields.
        search_results: Search callback that accepts ``(query, top_k)``.

    Returns:
        JSON response containing the search result envelope.
    """
    query = str(parsed["query"] or "")
    top_k = coerce_top_k(parsed["top_k"])
    return JSONResponse(format_search_response(search_results(query, top_k)))


def build_http_fetch_response(
    parsed: dict[str, object | None],
    *,
    fetch_result: FetchResultCallback,
) -> Response:
    """Run an HTTP fetch request and return the matching JSON payload.

    Args:
        parsed: Parsed HTTP request fields.
        fetch_result: Fetch callback that accepts one chunk ID.

    Returns:
        JSON response containing the fetch result or the not-found payload.
    """
    chunk_id = str(parsed["id"] or "")
    result = fetch_result(chunk_id)
    if result is None:
        return JSONResponse(format_missing_fetch_http_error(chunk_id), status_code=200)
    return JSONResponse(result)


def require_http_auth(
    request: Request,
    *,
    request_authorizer: MCPRequestAuthorizer,
) -> Response | None:
    """Return the route auth error response for an unauthorized request, if any.

    Args:
        request: Incoming HTTP request to authorize.
        request_authorizer: Request authorizer used for the route.

    Returns:
        Authorization error response when the request is not allowed, otherwise ``None``.
    """
    return request_authorizer.http_auth_error(request)


__all__ = [
    "FetchResultCallback",
    "HTTP_SEARCH_TOP_K_DEFAULT",
    "SearchResultsCallback",
    "build_http_fetch_response",
    "build_http_search_response",
    "coerce_top_k",
    "handle_http_request",
    "load_request_json",
    "parse_http_request_fields",
    "require_http_auth",
]
