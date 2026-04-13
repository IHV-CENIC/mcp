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

import sys
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parent

if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from indexer_cli_framework import (  # noqa: E402
    REPO_ROOT,
    add_collection_arg,
    add_embedding_model_arg,
    add_extensions_arg,
    add_force_reindex_arg,
    add_max_files_arg,
    add_path_arg,
    add_qdrant_url_arg,
    add_recreate_collection_arg,
    add_state_path_arg,
    build_parser,
    positive_int_or_none,
    print_index_summary,
)
from ihv.indexer import index_code_files  # noqa: E402


def _build_parser() -> object:
    """Build the CLI parser for the code indexing command."""
    parser = build_parser("Index code files into Qdrant")
    add_path_arg(
        parser,
        "--repo-root",
        default=REPO_ROOT,
        help_text="Root directory of the repository to index",
    )
    add_qdrant_url_arg(parser)
    add_collection_arg(parser, default="ihv_code")
    add_embedding_model_arg(parser, default="BAAI/bge-small-en-v1.5")
    add_state_path_arg(
        parser,
        flag="--state-path",
        default=REPO_ROOT / "data" / "code_index_state.json",
        help_text="Path to state file tracking indexed files",
    )
    add_extensions_arg(
        parser,
        default=[".py"],
        help_text="File extensions to index (default: .py)",
    )
    add_max_files_arg(parser)
    add_force_reindex_arg(parser)
    add_recreate_collection_arg(parser)
    return parser


def main() -> int:
    """CLI entrypoint: index repository code files into Qdrant."""
    args = _build_parser().parse_args()

    result = index_code_files(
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

    print_index_summary(result, style="multiline", label="Indexing complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
