"""Thin wrapper to run the MCP server from this repo.

This script ensures `mcp/src/` is on `sys.path` and then delegates to
`ihv.mcp_server.main()`.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "mcp" / "src"))


if __name__ == "__main__":
    from ihv.mcp_server import main

    main()
