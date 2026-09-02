"""Map and dispatch shared MCP indexer CLI execution settings."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ihv.indexer_cli_parser import IndexerCommandParserSpec
from ihv.indexer_cli_summary import print_index_summary
from ihv.indexer_entrypoint_helpers import IndexerRunSettings
from scripts.numeric_values import positive_int_or_none as _positive_int_or_none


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


def build_indexer_run_settings(
    args: argparse.Namespace,
    parser_spec: IndexerCommandParserSpec,
) -> IndexerRunSettings:
    """Map one shared indexer parser namespace to runtime settings.

    The parser specification owns the artifact-specific path, state, and force destinations.
    Optional extension arguments are detected from the namespace because the paper command
    intentionally relies on its indexer's PDF default instead of exposing ``--extensions``.

    Args:
        args: Parsed indexer command arguments.
        parser_spec: Parser specification that produced ``args``.

    Returns:
        Shared source, Qdrant target, state, and execution settings for a typed indexer.
    """

    return IndexerRunSettings(
        root_dir=getattr(args, _flag_destination(parser_spec.path_flag)),
        state_path=getattr(args, _flag_destination(parser_spec.state_flag)),
        qdrant_url=args.qdrant_url,
        collection=args.collection,
        embedding_model=args.embedding_model,
        extensions=getattr(args, "extensions", None),
        max_files=_positive_int_or_none(args.max_files),
        force_reindex=bool(getattr(args, parser_spec.force_dest)),
        recreate_collection=bool(args.recreate_collection),
    )


def _flag_destination(flag: str) -> str:
    """Return argparse's default namespace destination for one long option.

    Args:
        flag: Long option such as ``--papers-dir``.

    Returns:
        Namespace attribute name produced by argparse.
    """

    return flag.removeprefix("--").replace("-", "_")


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


def run_indexer_cli_main(
    argv: Sequence[str] | None = None,
    *,
    parser_factory: Callable[[], argparse.ArgumentParser],
    run_indexer: Callable[[argparse.Namespace], Mapping[str, Any]],
    summary_style: str = "multiline",
    summary_label: str = "Indexing complete",
    include_failed: bool = True,
) -> int:
    """Build and run one package-owned indexer command.

    This adapter keeps parser construction lazy so repeated in-process command calls retain the
    former fresh-parser behavior while entrypoint modules can bind their local parser and typed
    request mapper without repeating the same ``main`` wrapper.

    Args:
        argv: Optional argument vector to parse instead of process-level ``sys.argv``.
        parser_factory: Callback that returns a fresh artifact-specific parser.
        run_indexer: Callback that maps parsed arguments to an indexing result.
        summary_style: Summary output style passed to ``print_index_summary``.
        summary_label: Summary label passed to ``print_index_summary``.
        include_failed: Whether the summary should include the failed count.

    Returns:
        ``0`` after successful parser construction and shared CLI dispatch.
    """

    return run_indexer_cli(
        IndexerCliRunSpec(
            parser=parser_factory(),
            run_indexer=run_indexer,
            summary_style=summary_style,
            summary_label=summary_label,
            include_failed=include_failed,
        ),
        argv=argv,
    )


__all__ = [
    "IndexerCliRunSpec",
    "build_indexer_run_settings",
    "run_indexer_cli",
    "run_indexer_cli_main",
]
