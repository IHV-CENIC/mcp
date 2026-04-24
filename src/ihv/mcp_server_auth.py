"""Shared auth helpers for MCP HTTP routes and tool middleware."""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
from typing import Any

from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_request
from fastmcp.server.middleware import Middleware, MiddlewareContext
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ihv.mcp_server_config import AllowedNetwork, MCPAccessConfig


@dataclass(frozen=True)
class MCPRequestAuthorizer:
    """Shared request auth checks for HTTP routes and MCP middleware."""

    api_key: str | None
    api_key_header: str
    allowed_networks: tuple[AllowedNetwork, ...]

    def has_access_controls(self) -> bool:
        """Return whether any request access control is active."""
        return bool(self.api_key) or bool(self.allowed_networks)

    def extract_api_key(self, request: Request) -> str | None:
        """Extract an API key from headers or query params using the current policy."""
        header_key = self.api_key_header.strip()
        key = request.headers.get(header_key)
        if not key:
            auth = request.headers.get("authorization")
            if auth and auth.lower().startswith("bearer "):
                key = auth[7:].strip()
        if not key:
            key = request.query_params.get("api_key")
        return key

    def is_request_allowed(self, request: Request) -> bool:
        """Return whether the request satisfies the configured CIDR and API-key checks."""
        if self.allowed_networks:
            client_host = request.client.host if request.client else ""
            if not client_host:
                return False
            try:
                client_ip = ipaddress.ip_address(client_host)
            except ValueError:
                return False
            if not any(client_ip in net for net in self.allowed_networks):
                return False
        if self.api_key:
            key = self.extract_api_key(request)
            if key != self.api_key:
                return False
        return True

    def http_auth_error(self, request: Request) -> Response | None:
        """Return a standard HTTP auth error when the request is not allowed."""
        if not self.has_access_controls() or self.is_request_allowed(request):
            return None
        return JSONResponse({"error": "unauthorized"}, status_code=401)


def build_request_authorizer(config: MCPAccessConfig) -> MCPRequestAuthorizer:
    """Build a request authorizer from the access-specific MCP config."""
    return MCPRequestAuthorizer(
        api_key=config.api_key,
        api_key_header=config.api_key_header,
        allowed_networks=config.allowed_networks,
    )


class AccessControlMiddleware(Middleware):
    """Apply the shared request authorizer to MCP tool invocations."""

    def __init__(self, authorizer: MCPRequestAuthorizer) -> None:
        """Store the shared request authorizer."""
        self.authorizer = authorizer

    async def on_request(
        self,
        context: MiddlewareContext[Any],
        call_next: Any,
    ) -> Any:
        """Reject requests that fail access-control checks before passing to the next
        handler."""
        if not self.authorizer.has_access_controls():
            return await call_next(context)
        try:
            request = get_http_request()
        except Exception as exc:
            raise ToolError("Unauthorized") from exc
        if not self.authorizer.is_request_allowed(request):
            raise ToolError("Unauthorized")
        return await call_next(context)


__all__ = [
    "AccessControlMiddleware",
    "MCPRequestAuthorizer",
    "build_request_authorizer",
]
