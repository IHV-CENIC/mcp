"""Shared file discovery helpers for retrieval sources."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence


_DISCOVERY_IGNORED_PARTS = frozenset(
    {
        "__pycache__",
        "node_modules",
        "build",
        "dist",
        "target",
        "venv",
        "__MACOSX",
    }
)


def is_ignored_discovery_path(path: Path) -> bool:
    """Return whether a discovered path should be skipped."""
    return any(part.startswith(".") or part in _DISCOVERY_IGNORED_PARTS for part in path.parts)


def iter_files_by_extensions(
    root: str | Path,
    *,
    extensions: Sequence[str],
) -> Iterable[Path]:
    """Yield files under a directory that match the requested extensions.

    Results are returned in stable path order and skip hidden/platform artifact
    directories such as `__MACOSX`, dot-prefixed entries, and common build
    output folders.
    """
    suffixes = {extension.casefold() for extension in extensions}
    if not suffixes:
        return

    root_path = Path(root)
    matches = (
        path
        for path in root_path.rglob("*")
        if path.is_file()
        and path.suffix.casefold() in suffixes
        and not is_ignored_discovery_path(path)
    )
    yield from sorted(matches)
