"""Path bootstrap helpers for repo-local MCP scripts."""

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
MCP_SRC = REPO_ROOT / "mcp" / "src"


def ensure_on_sys_path(path: Path | str) -> str:
    """Insert a path at the front of ``sys.path`` when it is not already present.

    Args:
        path: Filesystem path that should be importable.

    Returns:
        The normalized string value that was ensured on ``sys.path``.
    """
    resolved = str(path)
    if resolved not in sys.path:
        sys.path.insert(0, resolved)
    return resolved


def ensure_mcp_src_on_path() -> Path:
    """Ensure the repository's ``mcp/src`` tree is importable for script entrypoints.

    Returns:
        The ``mcp/src`` path that was ensured on ``sys.path``.
    """
    ensure_on_sys_path(MCP_SRC)
    return MCP_SRC


__all__ = [
    "MCP_SRC",
    "REPO_ROOT",
    "ensure_mcp_src_on_path",
    "ensure_on_sys_path",
]
