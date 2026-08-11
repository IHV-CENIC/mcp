"""Extract canonical code-symbol records from Python abstract syntax trees."""

from __future__ import annotations

import ast
from pathlib import Path

from ihv.chunk_models import CodeSymbolRecord
from ihv.code_metadata import CodeDocumentMeta


def extract_python_symbols(
    file_path: str | Path,
    *,
    metadata: CodeDocumentMeta,
) -> list[CodeSymbolRecord]:
    """Extract functions, classes, and direct methods from one Python file.

    The extractor intentionally fails soft for unreadable or syntactically invalid files so
    one bad source cannot abort a repository indexing run.

    Args:
        file_path: Python source file to parse.
        metadata: Precomputed repository and module metadata for the file.

    Returns:
        Canonical chunkable symbol records in AST walk order, or an empty list on read or parse
        errors.
    """

    path = Path(file_path)
    try:
        source_code = path.read_text(encoding="utf-8")
    except Exception:
        return []
    try:
        tree = ast.parse(source_code, filename=str(path))
    except SyntaxError:
        return []

    source_lines = source_code.splitlines()
    method_nodes = _direct_method_nodes(tree)
    return [
        _symbol_record(
            node,
            metadata=metadata,
            source_lines=source_lines,
            method_nodes=method_nodes,
        )
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    ]


def _direct_method_nodes(tree: ast.AST) -> set[int]:
    """Return identities of function nodes directly owned by any class body.

    Args:
        tree: Parsed Python syntax tree.

    Returns:
        Object identities for direct class-body functions classified as methods.
    """

    return {
        id(child)
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        for child in node.body
        if isinstance(child, ast.FunctionDef)
    }


def _source_segment(node: ast.AST, *, source_lines: list[str]) -> str:
    """Return the source lines spanned by one syntax node when available.

    Args:
        node: Syntax node with optional start and end line attributes.
        source_lines: Original source split into lines without terminators.

    Returns:
        Exact joined source lines, or an empty string when the span is unavailable.
    """

    line_start = getattr(node, "lineno", None)
    line_end = getattr(node, "end_lineno", None)
    if line_start is None or line_end is None or line_start > len(source_lines):
        return ""
    return "\n".join(source_lines[line_start - 1 : line_end])


def _symbol_record(
    node: ast.FunctionDef | ast.ClassDef,
    *,
    metadata: CodeDocumentMeta,
    source_lines: list[str],
    method_nodes: set[int],
) -> CodeSymbolRecord:
    """Convert one supported syntax node into the canonical symbol record.

    Args:
        node: Function or class syntax node.
        metadata: Repository metadata shared by all symbols in the file.
        source_lines: Original source split into lines without terminators.
        method_nodes: Identities of direct class-body functions.

    Returns:
        Chunkable record with stable source, module, type, span, and text fields.
    """

    if isinstance(node, ast.ClassDef):
        symbol_type = "class"
    elif id(node) in method_nodes:
        symbol_type = "method"
    else:
        symbol_type = "function"
    return CodeSymbolRecord(
        source_path=metadata.source_path,
        language=metadata.language,
        module=metadata.module,
        symbol_name=node.name,
        symbol_type=symbol_type,
        line_start=node.lineno,
        line_end=node.end_lineno or node.lineno,
        text=_source_segment(node, source_lines=source_lines),
        repo_path=metadata.repo_path,
    )


__all__ = ["extract_python_symbols"]
