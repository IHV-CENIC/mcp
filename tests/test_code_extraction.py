"""Regression coverage for direct MCP code metadata and Python symbol extraction."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import pytest

from ihv import code_indexer, code_metadata, python_symbol_extraction
from ihv.chunk_models import CodeSymbolRecord
from ihv.code_metadata import extract_code_metadata
from ihv.python_symbol_extraction import extract_python_symbols


def test_python_symbol_extraction_emits_canonical_records(tmp_path: Path) -> None:
    """Preserve AST order, direct-method classification, source spans, and repo paths."""

    source_path = tmp_path / "pkg" / "sample.py"
    source_path.parent.mkdir()
    source_path.write_text(
        """def top_level():
    return 1

class Worker:
    def run(self):
        def nested():
            return 2
        return nested()

    async def ignored_async_method(self):
        return 3

async def ignored_async_function():
    return 4
""",
        encoding="utf-8",
    )
    metadata = extract_code_metadata(source_path, repo_root=tmp_path)

    symbols = extract_python_symbols(source_path, metadata=metadata)

    assert all(isinstance(symbol, CodeSymbolRecord) for symbol in symbols)
    assert [(symbol.symbol_name, symbol.symbol_type) for symbol in symbols] == [
        ("top_level", "function"),
        ("Worker", "class"),
        ("run", "method"),
        ("nested", "function"),
    ]
    assert symbols[0].module == "pkg.sample"
    assert symbols[0].repo_path == "pkg/sample.py"
    assert symbols[0].text == "def top_level():\n    return 1"
    assert symbols[2].line_start == 5
    assert symbols[2].line_end == 8


def test_python_symbol_extraction_fails_soft_for_unreadable_or_invalid_files(
    tmp_path: Path,
) -> None:
    """Keep one malformed source from aborting a repository indexing run."""

    invalid_path = tmp_path / "invalid.py"
    invalid_path.write_text("def broken(:\n", encoding="utf-8")
    invalid_meta = extract_code_metadata(invalid_path, repo_root=tmp_path)
    missing_path = tmp_path / "missing.py"
    missing_meta = extract_code_metadata(missing_path, repo_root=tmp_path)

    assert extract_python_symbols(invalid_path, metadata=invalid_meta) == []
    assert extract_python_symbols(missing_path, metadata=missing_meta) == []


def test_code_metadata_owns_language_and_module_projection(tmp_path: Path) -> None:
    """Derive package modules and language labels without invoking AST extraction."""

    package_init = tmp_path / "pkg" / "__init__.py"
    package_init.parent.mkdir()
    package_init.write_text("", encoding="utf-8")

    metadata = extract_code_metadata(package_init, repo_root=tmp_path)

    assert metadata == code_metadata.CodeDocumentMeta(
        source_path=package_init.as_posix(),
        language="python",
        module="pkg",
        repo_path="pkg/__init__.py",
    )
    with pytest.raises(ValueError):
        extract_code_metadata(package_init, repo_root=tmp_path / "elsewhere")


def test_code_extraction_owners_do_not_restore_the_aggregate_or_duplicate_contract() -> None:
    """Keep consumers on direct owners with one canonical symbol-record dataclass."""

    indexer_source = Path(code_indexer.__file__).read_text(encoding="utf-8")

    assert find_spec("ihv.code_extract") is None
    assert code_metadata.__all__ == ["CodeDocumentMeta", "extract_code_metadata"]
    assert python_symbol_extraction.__all__ == ["extract_python_symbols"]
    assert not hasattr(python_symbol_extraction, "CodeSymbol")
    assert "CodeSymbolRecord(" not in indexer_source
    assert "ihv.code_extract" not in indexer_source
