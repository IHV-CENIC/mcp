"""Shared subprocess helpers for shell-driven indexing utilities."""

from __future__ import annotations

from collections.abc import Sequence
import shutil
import subprocess


def require_binary(name: str) -> str:
    """Return the path to a required CLI binary or raise if it is unavailable."""
    binary = shutil.which(name)
    if not binary:
        raise FileNotFoundError(f"Required binary not found in PATH: {name}")
    return binary


def run_process(args: Sequence[str]) -> str:
    """Run a command, capturing stdout as stripped text."""
    result = subprocess.run(
        list(args),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()
