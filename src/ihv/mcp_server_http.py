"""HTTP request parsing and route wiring for the MCP server."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response

from ihv.mcp_server_auth import MCPRequestAuthorizer
from ihv.result_formatting import format_missing_fetch_http_error, format_search_response

HTTP_SEARCH_TOP_K_DEFAULT = 8
SearchResultsCallback = Callable[[str, int], list[dict[str, str]]]
FetchResultCallback = Callable[[str], dict[str, Any] | None]


async def load_request_json(request: Request) -> dict[str, object]:
    """Best-effort JSON body loader for HTTP wrappers.

    Args:
        request: Incoming Starlette request.

    Returns:
        Parsed JSON body when it is a mapping, otherwise an empty mapping.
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


def register_http_routes(
    mcp: FastMCP,
    *,
    request_authorizer: MCPRequestAuthorizer,
    search_results: SearchResultsCallback,
    fetch_result: FetchResultCallback,
) -> None:
    """Register the HTTP health, SSE, search, and fetch routes on the server.

    Args:
        mcp: FastMCP application instance to extend.
        request_authorizer: Request authorizer applied to every route.
        search_results: Callback that runs a search for ``(query, top_k)``.
        fetch_result: Callback that fetches one result by chunk ID.
    """

    @mcp.custom_route("/health", methods=["GET"], include_in_schema=False)
    async def health(request: Request) -> Response:
        """Health check endpoint."""
        auth_error = require_http_auth(request, request_authorizer=request_authorizer)
        if auth_error:
            return auth_error
        return JSONResponse({"status": "ok"})

    @mcp.custom_route("/sse", methods=["GET"], include_in_schema=False)
    async def sse_no_slash_redirect(request: Request) -> Response:
        """Redirect `/sse` to the canonical `/sse/` path."""
        auth_error = require_http_auth(request, request_authorizer=request_authorizer)
        if auth_error:
            return auth_error
        return RedirectResponse(url="/sse/", status_code=307)

    @mcp.custom_route("/search", methods=["GET", "POST"], include_in_schema=False)
    async def http_search(request: Request) -> Response:
        """HTTP wrapper for search."""
        return await handle_http_request(
            request,
            request_authorizer=request_authorizer,
            fields=("query", "top_k"),
            processor=partial(build_http_search_response, search_results=search_results),
        )

    @mcp.custom_route("/fetch", methods=["GET", "POST"], include_in_schema=False)
    async def http_fetch(request: Request) -> Response:
        """HTTP wrapper for fetch."""
        return await handle_http_request(
            request,
            request_authorizer=request_authorizer,
            fields=("id",),
            processor=partial(build_http_fetch_response, fetch_result=fetch_result),
        )


__all__ = [
    "HTTP_SEARCH_TOP_K_DEFAULT",
    "build_http_fetch_response",
    "build_http_search_response",
    "coerce_top_k",
    "handle_http_request",
    "load_request_json",
    "parse_http_request_fields",
    "require_http_auth",
    "register_http_routes",
]
