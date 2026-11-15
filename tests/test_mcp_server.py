"""Cover the MCP server's direct FastMCP 3 tool-registry contract."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastmcp import FastMCP
from ihv import mcp_server
from ihv.mcp_server_auth import AccessControlMiddleware, MCPRequestAuthorizer


def _echo_tool(query: str) -> str:
    """Return a query unchanged for FastMCP tool-registration tests."""

    return query


def _server_with_tool(tool_name: str) -> FastMCP:
    """Create a FastMCP server with one named tool for registry assertions."""

    server = FastMCP("tool-registry-test")
    server.tool(name=tool_name)(_echo_tool)
    return server


def test_allowed_tool_registry_uses_fastmcp_3_public_api() -> None:
    """Allow the two declared MCP tools without private registry inspection."""

    search = _server_with_tool("search")
    fetch = _server_with_tool("fetch")

    asyncio.run(mcp_server._assert_allowed_tools(search))
    asyncio.run(mcp_server._assert_allowed_tools(fetch))

    source = Path(mcp_server.__file__).read_text(encoding="utf-8")
    assert "await server.list_tools(run_middleware=False)" in source
    assert 'getattr(server, "tools"' not in source
    assert 'getattr(server, "_tools"' not in source
    requirements_path = Path(__file__).parents[1] / "requirements.txt"
    requirements = requirements_path.read_text(encoding="utf-8")
    assert "fastmcp>=3.4.7,<4.0.0" in requirements


def test_tool_registry_rejects_unexpected_fastmcp_tool() -> None:
    """Reject registrations outside the fixed IHV MCP tool contract."""

    with pytest.raises(RuntimeError, match=r"Unexpected MCP tools registered: \['admin'\]"):
        asyncio.run(mcp_server._assert_allowed_tools(_server_with_tool("admin")))


def test_allowed_tool_registry_bypasses_request_middleware_at_startup() -> None:
    """Inspect the construction-time registry without requiring an active HTTP request."""

    authorizer = MCPRequestAuthorizer(
        api_key="secret",
        api_key_header="x-api-key",
        allowed_networks=(),
    )
    server = FastMCP(
        "tool-registry-auth-test",
        middleware=[AccessControlMiddleware(authorizer)],
    )
    server.tool(name="search")(_echo_tool)

    asyncio.run(mcp_server._assert_allowed_tools(server))
