"""Run-dispatch helpers for MCP indexer CLI entrypoints."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ihv.indexer_cli_summary import print_index_summary


@dataclass(frozen=True)
class IndexerCliRunSpec:
    """Configuration bundle for one shared indexer CLI execution.

    Args:
        parser: Configured parser for the CLI entrypoint.
        run_indexer: Callback that executes indexing using the parsed arguments.
        summary_style: Summary output style passed to ``print_index_summary``. Defaults to the
            multiline standard used by code, image, and video indexing commands.
        summary_label: Summary label passed to ``print_index_summary``. Defaults to
            ``"Indexing complete"`` for those standard commands.
        include_failed: Whether the summary should include the failed count.
    """

    parser: argparse.ArgumentParser
    run_indexer: Callable[[argparse.Namespace], Mapping[str, Any]]
    summary_style: str = "multiline"
    summary_label: str = "Indexing complete"
    include_failed: bool = True


def run_indexer_cli(
    spec: IndexerCliRunSpec,
    argv: Sequence[str] | None = None,
) -> int:
    """Run one indexer CLI using a shared parse, dispatch, and summary-print flow.

    Args:
        spec: Typed run configuration for one indexer CLI.
        argv: Optional argument vector to parse instead of process-level ``sys.argv``.

    Returns:
        ``0`` after successful argument parsing, execution, and summary printing.
    """
    args = spec.parser.parse_args(argv)
    result = spec.run_indexer(args)
    print_index_summary(
        result,
        style=spec.summary_style,
        label=spec.summary_label,
        include_failed=spec.include_failed,
    )
    return 0


__all__ = [
    "IndexerCliRunSpec",
    "run_indexer_cli",
]
