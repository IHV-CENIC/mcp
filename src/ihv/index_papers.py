"""Run the package-owned CLI for incrementally indexing PDFs into Qdrant.

The :mod:`ihv.paper_indexer` module owns PDF processing. This module owns command-line
argument parsing and summary rendering for the supported ``python -m ihv.index_papers``
entrypoint.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ihv.indexer_cli_arguments import (
    add_chunking_args,
    add_parent_chunking_args,
)
from ihv.indexer_cli_parser import (
    IndexerCommandParserSpec,
    build_indexer_command_parser,
)
from ihv.indexer_cli_runner import (
    IndexerCliRunSpec,
    build_indexer_run_settings,
    run_indexer_cli,
)
from ihv.paper_indexer import PaperIndexRequest, index_papers
from scripts.numeric_values import positive_int_or_none as _positive_int_or_none


_PARSER_SPEC = IndexerCommandParserSpec(
    description="Incrementally index PDFs into Qdrant (extract -> chunk -> embed -> upsert).",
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


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the paper indexing command.

    Returns:
        Parser containing shared index settings and hierarchical chunk controls.
    """

    parser = build_indexer_command_parser(_PARSER_SPEC)
    add_chunking_args(parser, target_default=900, overlap_default=150)
    add_parent_chunking_args(parser)
    return parser


def _run_indexer(args: argparse.Namespace) -> dict[str, object]:
    """Map parsed CLI arguments onto the paper indexer entrypoint.

    Args:
        args: Parsed shared and paper-specific command arguments.

    Returns:
        Standard processed, skipped, and failed indexing summary.
    """

    return index_papers(
        PaperIndexRequest(
            run=build_indexer_run_settings(args, _PARSER_SPEC),
            target_tokens=args.target_tokens,
            overlap_tokens=args.overlap_tokens,
            parent_target_tokens=_positive_int_or_none(args.parent_target_tokens),
            parent_overlap_tokens=args.parent_overlap_tokens,
        )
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
        ),
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
