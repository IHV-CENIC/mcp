"""Thin wrapper to run the repo-local MCP server entrypoint.

The script bootstraps ``mcp/src`` onto ``sys.path`` so the checked-in package can run without
an editable install, then delegates to ``ihv.mcp_server.main()``.
"""

from __future__ import annotations

from indexer_cli_framework import ensure_mcp_src_on_path


ensure_mcp_src_on_path()


def main() -> None:
    """Delegate to the package-backed MCP server entrypoint."""

    from ihv.mcp_server import main as run_server

    run_server()


if __name__ == "__main__":
    main()
