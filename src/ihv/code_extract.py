"""Code file inspection and symbol extraction.

This module provides lightweight scanning utilities used by the code indexer:

- Determine the language/module metadata for a code file.
- Extract Python symbols (functions, classes, methods) using the `ast` module.
- Discover code files under a repository root with simple ignore rules.

The symbol extractor returns best-effort results and intentionally fails soft:
unreadable files or syntax errors return an empty list.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class CodeSymbol:
    """A code symbol (function, class, method) extracted from source.

    Attributes:
        source_path: POSIX path to the source file.
        language: Language identifier (currently only "python" is extracted).
        module: Dotted module path derived from the repository layout.
        symbol_name: The symbol name as written in source.
        symbol_type: One of "function", "class", "method".
        line_start: 1-based starting line number.
        line_end: 1-based ending line number.
        text: The extracted source code for the symbol.
    """

    source_path: str
    language: str
    module: str  # Dotted module path, e.g., "ihv.indexer"
    symbol_name: str
    symbol_type: str  # "function", "class", "method"
    line_start: int  # 1-based
    line_end: int  # 1-based
    text: str  # The full source code of the symbol


@dataclass(frozen=True)
class CodeDocumentMeta:
    """Metadata describing a code file.

    Attributes:
        source_path: POSIX path to the source file.
        language: Best-effort language guess based on extension.
        module: Dotted module path derived from the repository layout.
        repo_path: Path to the file relative to the repository root.
    """

    source_path: str
    language: str
    module: str
    repo_path: str  # Relative path from repo root


def extract_python_symbols(
    file_path: str | Path, *, repo_root: str | Path
) -> list[CodeSymbol]:
    """Extract functions, classes, and methods from a Python file.

    This parses the file into an AST and walks it to find `FunctionDef` and
    `ClassDef` nodes. Functions nested in a `ClassDef` body are labeled as
    methods.

    Args:
        file_path: Path to a Python source file.
        repo_root: Repository root used to compute a dotted module path.

    Returns:
        A list of extracted symbols. Returns an empty list on read/parse errors.
    """
    path = Path(file_path)
    repo_path = Path(repo_root)

    try:
        with path.open("r", encoding="utf-8") as f:
            source_code = f.read()
    except Exception:
        return []

    # Compute module path
    relative_path = path.relative_to(repo_path)
    module_parts = list(relative_path.parts[:-1])  # Remove filename
    if relative_path.stem != "__init__":
        module_parts.append(relative_path.stem)
    module = ".".join(module_parts) if module_parts else ""

    try:
        tree = ast.parse(source_code, filename=str(path))
    except SyntaxError:
        return []

    symbols: list[CodeSymbol] = []
    source_lines = source_code.splitlines()

    def _get_source_segment(node: ast.AST) -> str:
        """Return the source text spanned by an AST node.

        Args:
            node: AST node with `lineno` and `end_lineno` attributes.

        Returns:
            The corresponding slice of the original source code, or an empty
            string if the span is unavailable.
        """
        lineno = getattr(node, "lineno", None)
        end_lineno = getattr(node, "end_lineno", None)
        if lineno is None or end_lineno is None:
            return ""
        start = lineno - 1
        end = end_lineno
        if start >= len(source_lines):
            return ""
        return "\n".join(source_lines[start:end])

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            # Determine if it's a method (inside a class) or standalone function
            symbol_type = "function"
            for parent in ast.walk(tree):
                if isinstance(parent, ast.ClassDef):
                    if node in parent.body:
                        symbol_type = "method"
                        break

            symbols.append(
                CodeSymbol(
                    source_path=str(path.as_posix()),
                    language="python",
                    module=module,
                    symbol_name=node.name,
                    symbol_type=symbol_type,
                    line_start=node.lineno,
                    line_end=node.end_lineno or node.lineno,
                    text=_get_source_segment(node),
                )
            )
        elif isinstance(node, ast.ClassDef):
            symbols.append(
                CodeSymbol(
                    source_path=str(path.as_posix()),
                    language="python",
                    module=module,
                    symbol_name=node.name,
                    symbol_type="class",
                    line_start=node.lineno,
                    line_end=node.end_lineno or node.lineno,
                    text=_get_source_segment(node),
                )
            )

    return symbols


def extract_code_metadata(file_path: str | Path, *, repo_root: str | Path) -> CodeDocumentMeta:
    """Extract language and module metadata for a code file.

    Args:
        file_path: Path to the code file.
        repo_root: Repository root used to compute repo-relative/module paths.

    Returns:
        A `CodeDocumentMeta` record.
    """
    path = Path(file_path)
    repo_path = Path(repo_root)

    # Determine language from extension
    ext = path.suffix.lower()
    language = {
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
    }.get(ext, "unknown")

    # Compute module path
    relative_path = path.relative_to(repo_path)
    module_parts = list(relative_path.parts[:-1])
    if relative_path.stem != "__init__":
        module_parts.append(relative_path.stem)
    module = ".".join(module_parts) if module_parts else ""

    return CodeDocumentMeta(
        source_path=str(path.as_posix()),
        language=language,
        module=module,
        repo_path=str(relative_path.as_posix()),
    )


def iter_code_files(
    root: str | Path, *, extensions: list[str] | None = None
) -> Iterable[Path]:
    """
    Iterate over code files in a directory.

    The iterator applies basic ignore rules for common build artifacts and
    platform-specific sidecars.

    Args:
        root: Root directory to search
        extensions: File extensions to include (e.g., [".py", ".js"]).
                    Defaults to common code extensions.

    Yields:
        Paths to matching files.
    """
    if extensions is None:
        extensions = [".py", ".js", ".ts", ".java", ".go", ".rs", ".cpp", ".c", ".h"]

    root_path = Path(root)
    for ext in extensions:
        for path in root_path.rglob(f"*{ext}"):
            # Skip common ignore patterns
            if any(
                part.startswith(".")
                or part
                in {
                    "__pycache__",
                    "node_modules",
                    "build",
                    "dist",
                    "target",
                    "venv",
                    ".venv",
                    "__MACOSX",
                }
                for part in path.parts
            ):
                continue
            if path.name.startswith("._"):
                continue
            yield path
