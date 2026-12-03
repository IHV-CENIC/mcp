"""Smoke test the MCP server over SSE.

Run from the repository root with ``PYTHONPATH=src:../ihv python -m ihv.smoke_mcp_sse``.
The command verifies the HTTP health endpoint, then exercises the MCP ``search`` and ``fetch``
tools to confirm end-to-end SSE request and response wiring.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

import httpx
from fastmcp import Client


async def main() -> int:
    """Smoke test the ihv MCP server over SSE.

    Verifies ``/health``, then exercises the MCP ``search`` and ``fetch`` tools.

    Returns:
        ``0`` when the health check and both tool calls succeed.

    Raises:
        RuntimeError: If the health payload or tool responses are missing expected content.
    """
    parser = argparse.ArgumentParser(
        description="Smoke test ihv MCP server over SSE",
    )

    default_port = os.environ.get("MCP_PORT", "9291")
    default_base_url = os.environ.get(
        "MCP_BASE_URL",
        f"http://localhost:{default_port}",
    )

    parser.add_argument(
        "--base-url",
        default=default_base_url,
        help="Base URL like http://host:<port> (no trailing /sse)",
    )
    parser.add_argument(
        "--query",
        default="test",
        help="Query to issue via search()",
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")

    async with httpx.AsyncClient(timeout=10.0) as http:
        response = await http.get(f"{base_url}/health")
        response.raise_for_status()
        data = response.json()
        if data.get("status") != "ok":
            raise RuntimeError(f"Unexpected health response: {data}")

    async with Client(f"{base_url}/sse") as client:
        search_res = await client.call_tool(
            "search",
            {"query": args.query, "top_k": 3},
            raise_on_error=True,
        )

        text_blocks = search_res.content
        if not text_blocks:
            raise RuntimeError("search() returned no content blocks")

        first = text_blocks[0]
        text = getattr(first, "text", None)
        if not isinstance(text, str):
            raise RuntimeError(f"search() returned non-text content: {type(first)}")

        payload = json.loads(text)
        results = payload.get("results") or []
        if results:
            first_id = results[0]["id"]
            fetch_res = await client.call_tool(
                "fetch",
                {"id": first_id},
                raise_on_error=True,
            )
            if not fetch_res.content:
                raise RuntimeError("fetch() returned empty content")
            fetched = fetch_res.content[0]
            fetched_text = getattr(fetched, "text", None)
            if not isinstance(fetched_text, str) or not fetched_text.strip():
                raise RuntimeError(f"fetch() returned non-text/empty content: {type(fetched)}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except Exception as error:
        print(f"smoke test failed: {error}", file=sys.stderr)
        raise
