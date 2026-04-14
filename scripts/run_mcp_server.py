"""Thin wrapper to run the MCP server from this repo.

This script ensures `mcp/src/` is on `sys.path` and then delegates to
`ihv.mcp_server.main()`.
"""

from __future__ import annotations

from indexer_cli_framework import ensure_mcp_src_on_path


ensure_mcp_src_on_path()


if __name__ == "__main__":
    from ihv.mcp_server import main

    main()
