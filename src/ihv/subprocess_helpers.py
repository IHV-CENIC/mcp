"""Shared subprocess helpers for command-driven utilities."""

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


def run_text_command(
    args: Sequence[str],
    *,
    check: bool = False,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command with captured UTF-8 text output.

    Args:
        args: Command vector to execute.
        check: Whether to raise on a non-zero exit status.
        input_text: Optional stdin payload passed to the command.

    Returns:
        The completed process with stdout and stderr captured as text.
    """
    return subprocess.run(
        list(args),
        check=check,
        capture_output=True,
        text=True,
        input=input_text,
        encoding="utf-8",
        errors="replace",
    )
