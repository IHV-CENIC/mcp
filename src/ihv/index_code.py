"""Run the package-owned CLI for indexing repository code into Qdrant.

The :mod:`ihv.code_indexer` module owns file processing. This module owns command-line
argument parsing and summary rendering for the supported ``python -m ihv.index_code``
entrypoint.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ihv.code_indexer import index_code_files
from ihv.indexer_cli_parser import (
    IndexerCommandParserSpec,
    build_indexer_command_parser,
)
from ihv.indexer_cli_runner import (
    IndexerCliRunSpec,
    build_indexer_run_settings,
    run_indexer_cli,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
_PARSER_SPEC = IndexerCommandParserSpec(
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


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the code indexing command.

    Returns:
        Parser containing the shared source, target, and execution settings.
    """

    return build_indexer_command_parser(_PARSER_SPEC)


def _run_indexer(args: argparse.Namespace) -> dict[str, object]:
    """Map parsed CLI arguments onto the code indexer entrypoint.

    Args:
        args: Parsed shared code-indexing command arguments.

    Returns:
        Standard processed, skipped, and failed indexing summary.
    """

    return index_code_files(build_indexer_run_settings(args, _PARSER_SPEC))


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
