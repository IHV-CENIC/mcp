"""Run the package-owned CLI for indexing repository code into Qdrant.

The :mod:`ihv.code_indexer` module owns file processing. This module owns command-line
argument parsing and summary rendering for the supported ``python -m ihv.index_code``
entrypoint.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ihv.code_indexer import index_code_files
from ihv.indexer_cli_arguments import positive_int_or_none
from ihv.indexer_entrypoint_helpers import IndexerRunSettings
from ihv.indexer_cli_parser import (
    IndexerCommandParserSpec,
    build_indexer_command_parser,
)
from ihv.indexer_cli_runner import IndexerCliRunSpec, run_indexer_cli


REPO_ROOT = Path(__file__).resolve().parents[3]


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the code indexing command.

    Returns:
        Parser containing the shared source, target, and execution settings.
    """

    return build_indexer_command_parser(
        IndexerCommandParserSpec(
            description="Index code files into Qdrant",
            path_flag="--repo-root",
            path_help="Root directory of the repository to index",
            path_default=REPO_ROOT,
            collection_default="ihv_code",
            embedding_model_default="BAAI/bge-small-en-v1.5",
            state_flag="--state-path",
            state_default=REPO_ROOT / "data" / "code_index_state.json",
            state_help="Path to state file tracking indexed files",
            extensions_default=(".py",),
            extensions_help="File extensions to index (default: .py)",
        )
    )


def _run_indexer(args: Any) -> dict[str, object]:
    """Map parsed CLI arguments onto the code indexer entrypoint.

    Args:
        args: Parsed shared code-indexing command arguments.

    Returns:
        Standard processed, skipped, and failed indexing summary.
    """

    return index_code_files(
        IndexerRunSettings(
            root_dir=args.repo_root,
            state_path=args.state_path,
            qdrant_url=args.qdrant_url,
            collection=args.collection,
            embedding_model=args.embedding_model,
            extensions=args.extensions,
            max_files=positive_int_or_none(args.max_files),
            force_reindex=args.force_reindex,
            recreate_collection=args.recreate_collection,
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the code-indexing CLI and return its process exit code.

    Args:
        argv: Optional command-line arguments excluding the executable name.

    Returns:
        A process-style status code after indexing or parser handling completes.
    """

    return run_indexer_cli(
        IndexerCliRunSpec(
            parser=_build_parser(),
            run_indexer=_run_indexer,
        ),
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
