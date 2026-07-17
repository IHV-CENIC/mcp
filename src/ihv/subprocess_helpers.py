"""Shared subprocess helpers for command-driven utilities.

These wrappers keep command execution behavior consistent across small CLI-facing helpers by
standardizing text encoding, captured output, and binary lookup errors.
"""

from __future__ import annotations

from collections.abc import Sequence
import shutil
import subprocess
from typing import Any as _Any


def require_binary(name: str) -> str:
    """Return the path to a required CLI binary.

    Args:
        name: Executable name to look up on the current ``PATH``.

    Returns:
        Absolute or shell-resolved path to the requested executable.

    Raises:
        FileNotFoundError: Raised when the executable is not available on ``PATH``.
    """
    binary = shutil.which(name)
    if not binary:
        raise FileNotFoundError(f"Required binary not found in PATH: {name}")
    return binary


def run_text_command(
    args: Sequence[str],
    *,
    check: bool = False,
    input_text: str | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command with captured UTF-8 text output.

    Args:
        args: Command vector to execute.
        check: Whether to raise on a non-zero exit status.
        input_text: Optional stdin payload passed to the command.
        timeout: Optional maximum runtime in seconds.

    Returns:
        The completed process with stdout and stderr captured as text.

    Raises:
        subprocess.CalledProcessError: Raised when ``check`` is ``True`` and the command exits
            non-zero.
    """
    run_kwargs: dict[str, _Any] = {
        "check": check,
        "capture_output": True,
        "text": True,
        "input": input_text,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if timeout is not None:
        run_kwargs["timeout"] = timeout
    return subprocess.run(
        list(args),
        **run_kwargs,
    )
