"""Map and dispatch shared MCP indexer CLI execution settings."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ihv.indexer_cli_parser import IndexerCommandParserSpec
from ihv.indexer_cli_summary import print_index_summary
from ihv.indexer_entrypoint_helpers import IndexerRunSettings
from common.numeric_values import positive_int_or_none as _positive_int_or_none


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


def run_indexer_cli_main(
    argv: Sequence[str] | None = None,
    *,
    parser_factory: Callable[[], argparse.ArgumentParser],
    run_indexer: Callable[[argparse.Namespace], Mapping[str, Any]],
    summary_style: str = "multiline",
    summary_label: str = "Indexing complete",
    include_failed: bool = True,
) -> int:
    """Parse, dispatch, and summarize one package-owned indexer command.

    Build the parser on every invocation. Entrypoints supply their parser factory,
    artifact request mapper, and summary policy directly. Parsing and indexing errors
    propagate before any completion summary is printed.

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

    parser = parser_factory()
    args = parser.parse_args(argv)
    result = run_indexer(args)
    print_index_summary(
        result,
        style=summary_style,
        label=summary_label,
        include_failed=include_failed,
    )
    return 0


__all__ = ["build_indexer_run_settings", "run_indexer_cli_main"]
