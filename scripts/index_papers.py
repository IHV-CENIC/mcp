"""CLI: index PDFs into Qdrant.

This is a thin command-line wrapper around `ihv.indexer.index_papers`.
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parent

if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from indexer_cli_framework import (  # noqa: E402
    add_chunking_args,
    add_collection_arg,
    add_embedding_model_arg,
    add_force_reindex_arg,
    add_max_files_arg,
    add_parent_chunking_args,
    add_path_arg,
    add_qdrant_url_arg,
    add_recreate_collection_arg,
    add_state_path_arg,
    build_parser,
    positive_int_or_none,
    print_index_summary,
)
from ihv.indexer import index_papers  # noqa: E402


def _build_parser() -> object:
    """Build the CLI parser for the paper indexing command."""
    parser = build_parser(
        "Incrementally index PDFs into Qdrant (extract -> chunk -> embed -> upsert)."
    )
    add_path_arg(
        parser,
        "--papers-dir",
        default=Path("papers"),
        help_text="Directory containing PDFs to index",
    )
    add_qdrant_url_arg(parser)
    add_collection_arg(parser, default="ihv_chunks")
    add_state_path_arg(
        parser,
        flag="--state",
        default=Path("data/index_state.json"),
        help_text="Path to state file tracking indexed PDFs",
    )
    add_embedding_model_arg(parser, default="BAAI/bge-base-en-v1.5")
    add_chunking_args(parser, target_default=900, overlap_default=150)
    add_parent_chunking_args(parser)
    add_max_files_arg(parser)
    add_force_reindex_arg(parser, flag="--force", dest="force")
    add_recreate_collection_arg(parser)
    return parser


def main() -> int:
    """CLI entrypoint: incrementally index PDFs into Qdrant for retrieval."""
    args = _build_parser().parse_args()

    result = index_papers(
        papers_dir=args.papers_dir,
        qdrant_url=args.qdrant_url,
        collection=args.collection,
        embedding_model=args.embedding_model,
        target_tokens=args.target_tokens,
        overlap_tokens=args.overlap_tokens,
        parent_target_tokens=positive_int_or_none(args.parent_target_tokens),
        parent_overlap_tokens=args.parent_overlap_tokens,
        state_path=args.state,
        max_files=positive_int_or_none(args.max_files),
        force_reindex=bool(args.force),
        recreate_collection=bool(args.recreate_collection),
    )

    print_index_summary(
        result,
        style="single-line",
        label="Indexed PDFs",
        include_failed=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
