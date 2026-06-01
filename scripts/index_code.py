#!/usr/bin/env python3
"""
Index code files into Qdrant for RAG search.

Usage:
    python mcp/scripts/index_code.py \\
        --repo-root /path/to/repo \\
        --qdrant-url http://localhost:6333 \\
        --collection ihv_code \\
        --state-path data/code_index_state.json
"""

from __future__ import annotations

import argparse
from typing import Any

from indexer_cli_framework import (  # noqa: E402
    REPO_ROOT,
    build_indexer_command_parser,
    positive_int_or_none,
    run_indexer_cli,
)
from ihv.code_indexer import index_code_files  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the code indexing command."""
    return build_indexer_command_parser(
        "Index code files into Qdrant",
        path_flag="--repo-root",
        path_help="Root directory of the repository to index",
        path_default=REPO_ROOT,
        collection_default="ihv_code",
        embedding_model_default="BAAI/bge-small-en-v1.5",
        state_flag="--state-path",
        state_default=REPO_ROOT / "data" / "code_index_state.json",
        state_help="Path to state file tracking indexed files",
        extensions_default=[".py"],
        extensions_help="File extensions to index (default: .py)",
    )


def _run_indexer(args: Any) -> dict[str, object]:
    """Map parsed CLI arguments onto the code indexer entrypoint."""
    return index_code_files(
        repo_root=args.repo_root,
        qdrant_url=args.qdrant_url,
        collection=args.collection,
        embedding_model=args.embedding_model,
        state_path=args.state_path,
        extensions=args.extensions,
        max_files=positive_int_or_none(args.max_files),
        force_reindex=args.force_reindex,
        recreate_collection=args.recreate_collection,
    )


def main() -> int:
    """CLI entrypoint: index repository code files into Qdrant."""
    return run_indexer_cli(
        parser=_build_parser(),
        run_indexer=_run_indexer,
        summary_style="multiline",
        summary_label="Indexing complete",
    )


if __name__ == "__main__":
    raise SystemExit(main())
