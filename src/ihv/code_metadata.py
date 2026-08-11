"""Describe code files independently of language-specific symbol extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


LANGUAGE_BY_SUFFIX = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
}


@dataclass(frozen=True)
class CodeDocumentMeta:
    """Metadata describing one repository code file.

    Attributes:
        source_path: POSIX path to the source file.
        language: Best-effort language guess based on extension.
        module: Dotted module path derived from the repository layout.
        repo_path: POSIX path relative to the repository root.
    """

    source_path: str
    language: str
    module: str
    repo_path: str


def extract_code_metadata(
    file_path: str | Path,
    *,
    repo_root: str | Path,
) -> CodeDocumentMeta:
    """Build language and repository metadata for one code file.

    Args:
        file_path: Path to the code file.
        repo_root: Repository root used to compute relative and module paths.

    Returns:
        Stable code-document metadata for indexing and symbol extraction.

    Raises:
        ValueError: If ``file_path`` is outside ``repo_root``.
    """

    path = Path(file_path)
    relative_path = path.relative_to(Path(repo_root))
    module_parts = list(relative_path.parts[:-1])
    if relative_path.stem != "__init__":
        module_parts.append(relative_path.stem)
    return CodeDocumentMeta(
        source_path=path.as_posix(),
        language=LANGUAGE_BY_SUFFIX.get(path.suffix.lower(), "unknown"),
        module=".".join(module_parts),
        repo_path=relative_path.as_posix(),
    )


__all__ = ["CodeDocumentMeta", "extract_code_metadata"]
