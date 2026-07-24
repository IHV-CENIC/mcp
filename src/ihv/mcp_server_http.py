"""Register MCP HTTP transport routes with the configured server callbacks.

Request parsing, authorization, and JSON response shaping live in
:mod:`ihv.mcp_server_http_requests` so this module owns only FastMCP route
binding and route-specific redirect/health responses.
"""

from __future__ import annotations

from functools import partial

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response

from ihv.mcp_server_auth import MCPRequestAuthorizer
from ihv.mcp_server_http_requests import (
    FetchResultCallback,
    SearchResultsCallback,
    build_http_fetch_response,
    build_http_search_response,
    handle_http_request,
    require_http_auth,
)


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
    "register_http_routes",
]
