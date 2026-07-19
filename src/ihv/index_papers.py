"""Run the package-owned CLI for incrementally indexing PDFs into Qdrant.

The :mod:`ihv.paper_indexer` module owns PDF processing. This module owns command-line
argument parsing and summary rendering for the supported ``python -m ihv.index_papers``
entrypoint.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ihv.indexer_cli_arguments import (
    add_chunking_args,
    add_parent_chunking_args,
    positive_int_or_none,
)
from ihv.indexer_cli_parser import (
    IndexerCommandParserSpec,
    build_indexer_command_parser,
)
from ihv.indexer_cli_runner import IndexerCliRunSpec, run_indexer_cli
from ihv.paper_indexer import index_papers


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the paper indexing command."""

    parser = build_indexer_command_parser(
        IndexerCommandParserSpec(
            description=(
                "Incrementally index PDFs into Qdrant (extract -> chunk -> embed -> upsert)."
            ),
            path_flag="--papers-dir",
            path_help="Directory containing PDFs to index",
            path_default=Path("papers"),
            collection_default="ihv_chunks",
            embedding_model_default="BAAI/bge-base-en-v1.5",
            state_flag="--state",
            state_default=Path("data/index_state.json"),
            state_help="Path to state file tracking indexed PDFs",
            force_flag="--force",
            force_dest="force",
        )
    )
    add_chunking_args(parser, target_default=900, overlap_default=150)
    add_parent_chunking_args(parser)
    return parser


def _run_indexer(args: Any) -> dict[str, object]:
    """Map parsed CLI arguments onto the paper indexer entrypoint."""

    return index_papers(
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the paper-indexing CLI and return its process exit code.

    Args:
        argv: Optional command-line arguments excluding the executable name.

    Returns:
        A process-style status code after indexing or parser handling completes.
    """

    return run_indexer_cli(
        IndexerCliRunSpec(
            parser=_build_parser(),
            run_indexer=_run_indexer,
            summary_style="single-line",
            summary_label="Indexed PDFs",
            include_failed=False,
        ),
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
