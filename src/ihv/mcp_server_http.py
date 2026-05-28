"""HTTP request parsing and route wiring for the MCP server."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response

from ihv.mcp_server_auth import MCPRequestAuthorizer
from ihv.result_formatting import format_missing_fetch_http_error, format_search_response

HTTP_SEARCH_TOP_K_DEFAULT = 8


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


def first_present_value(
    source: Mapping[str, object],
    field_names: Sequence[str],
) -> object | None:
    """Return the first non-``None`` field value present in a mapping.

    Args:
        source: Source mapping to inspect.
        field_names: Candidate field names in lookup order.

    Returns:
        The first non-``None`` value found, or ``None`` when none of the fields are present.
    """
    for field_name in field_names:
        value = source.get(field_name)
        if value is not None:
            return value
    return None


async def parse_http_request_fields(
    request: Request,
    *,
    get_fields: Mapping[str, Sequence[str]],
    post_fields: Mapping[str, Sequence[str]],
) -> dict[str, object | None]:
    """Parse configured fields from either query params or a JSON request body.

    Args:
        request: Incoming HTTP request.
        get_fields: Canonical field names mapped to accepted GET aliases.
        post_fields: Canonical field names mapped to accepted POST aliases.

    Returns:
        Parsed field mapping keyed by canonical field name.
    """
    source: Mapping[str, object]
    field_aliases = get_fields
    if request.method == "GET":
        source = cast(Mapping[str, object], request.query_params)
    else:
        source = await load_request_json(request)
        field_aliases = post_fields

    return {
        field_name: first_present_value(source, aliases)
        for field_name, aliases in field_aliases.items()
    }


async def parse_http_request_fields_or_auth_error(
    request: Request,
    *,
    request_authorizer: MCPRequestAuthorizer,
    get_fields: Mapping[str, Sequence[str]],
    post_fields: Mapping[str, Sequence[str]],
) -> tuple[dict[str, object | None] | None, Response | None]:
    """Authorize a request and parse its configured fields.

    Args:
        request: Incoming HTTP request to inspect.
        request_authorizer: Request authorizer used for the route.
        get_fields: Field aliases to use for GET requests.
        post_fields: Field aliases to use for POST requests.

    Returns:
        A tuple of parsed fields and an optional auth error response.
    """
    auth_error = require_http_auth(request, request_authorizer=request_authorizer)
    if auth_error:
        return None, auth_error
    return (
        await parse_http_request_fields(
            request,
            get_fields=get_fields,
            post_fields=post_fields,
        ),
        None,
    )


async def handle_http_request(
    request: Request,
    *,
    request_authorizer: MCPRequestAuthorizer,
    get_fields: Mapping[str, Sequence[str]],
    post_fields: Mapping[str, Sequence[str]],
    processor: Callable[[dict[str, object | None]], Response],
) -> Response:
    """Authorize a request, parse its fields, and render a response.

    Args:
        request: Incoming HTTP request to process.
        request_authorizer: Request authorizer used for the route.
        get_fields: Field aliases to use for GET requests.
        post_fields: Field aliases to use for POST requests.
        processor: Callback that turns parsed fields into a response.

    Returns:
        The authorization error response or the processor's response.
    """
    parsed, auth_error = await parse_http_request_fields_or_auth_error(
        request,
        request_authorizer=request_authorizer,
        get_fields=get_fields,
        post_fields=post_fields,
    )
    if auth_error:
        return auth_error
    assert parsed is not None
    return processor(parsed)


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
    search_results: Callable[[str, int], list[dict[str, str]]],
    fetch_result: Callable[[str], dict[str, Any] | None],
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

        def build_response(parsed: dict[str, object | None]) -> Response:
            """Run a search and return JSON results."""
            query = str(parsed["query"] or "")
            top_k = coerce_top_k(parsed["top_k"])
            return JSONResponse(format_search_response(search_results(query, top_k)))

        return await handle_http_request(
            request,
            request_authorizer=request_authorizer,
            get_fields={
                "query": ("q", "query"),
                "top_k": ("top_k",),
            },
            post_fields={
                "query": ("q", "query", "text"),
                "top_k": ("top_k",),
            },
            processor=build_response,
        )

    @mcp.custom_route("/fetch", methods=["GET", "POST"], include_in_schema=False)
    async def http_fetch(request: Request) -> Response:
        """HTTP wrapper for fetch."""

        def build_response(parsed: dict[str, object | None]) -> Response:
            """Fetch one chunk by ID and return the JSON result."""
            chunk_id = str(parsed["id"] or "")
            result = fetch_result(chunk_id)
            if result is None:
                return JSONResponse(format_missing_fetch_http_error(chunk_id), status_code=200)
            return JSONResponse(result)

        return await handle_http_request(
            request,
            request_authorizer=request_authorizer,
            get_fields={"id": ("id",)},
            post_fields={"id": ("id",)},
            processor=build_response,
        )


__all__ = [
    "HTTP_SEARCH_TOP_K_DEFAULT",
    "coerce_top_k",
    "handle_http_request",
    "first_present_value",
    "load_request_json",
    "parse_http_request_fields",
    "parse_http_request_fields_or_auth_error",
    "require_http_auth",
    "register_http_routes",
]
