"""Build shared MCP indexer parsers from typed command specifications."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ihv.indexer_cli_arguments import (
    add_collection_arg,
    add_embedding_model_arg,
    add_extensions_arg,
    add_force_reindex_arg,
    add_max_files_arg,
    add_path_arg,
    add_qdrant_url_arg,
    add_recreate_collection_arg,
    add_state_path_arg,
)


@dataclass(frozen=True)
class IndexerCommandParserSpec:
    """Configuration bundle for one shared indexer CLI parser.

    Args:
        description: Parser description shown in ``--help`` output.
        path_flag: Primary path flag for the artifact root.
        path_help: Help text for the primary path flag.
        collection_default: Default Qdrant collection name.
        embedding_model_default: Default embedding model identifier.
        state_flag: Flag used for the state-file path.
        state_default: Default state-file path.
        state_help: Help text for the state-file path.
        path_default: Default value for the primary path flag when optional.
        path_required: Whether the primary path flag is required.
        extensions_default: Optional default extension list for discovery-driven CLIs.
        extensions_help: Help text for the extensions argument when used.
        force_flag: Flag name for the force-reindex toggle.
        force_dest: Namespace destination for the force-reindex toggle.
    """

    description: str
    path_flag: str
    path_help: str
    collection_default: str
    embedding_model_default: str
    state_flag: str
    state_default: Path
    state_help: str
    path_default: Path | None = None
    path_required: bool = False
    extensions_default: Sequence[str] | None = None
    extensions_help: str | None = None
    force_flag: str = "--force-reindex"
    force_dest: str = "force_reindex"


def build_parser(description: str) -> argparse.ArgumentParser:
    """Return a shared parser shell for indexer entrypoints."""
    return argparse.ArgumentParser(description=description)


def build_indexer_command_parser(
    spec: IndexerCommandParserSpec,
) -> argparse.ArgumentParser:
    """Build the shared parser shell used by the indexer CLI entrypoints.

    Args:
        spec: Typed parser configuration for one indexer CLI.

    Returns:
        The configured argument parser with the shared indexer CLI arguments installed.

    Raises:
        ValueError: If extension defaults are supplied without extension help text.
    """
    parser = build_parser(spec.description)
    add_path_arg(
        parser,
        spec.path_flag,
        default=spec.path_default,
        required=spec.path_required,
        help_text=spec.path_help,
    )
    add_qdrant_url_arg(parser)
    add_collection_arg(parser, default=spec.collection_default)
    add_embedding_model_arg(parser, default=spec.embedding_model_default)
    add_state_path_arg(
        parser,
        flag=spec.state_flag,
        default=spec.state_default,
        help_text=spec.state_help,
    )
    if spec.extensions_default is not None:
        if spec.extensions_help is None:
            raise ValueError("extensions_help is required when extensions_default is provided")
        add_extensions_arg(
            parser,
            default=list(spec.extensions_default),
            help_text=spec.extensions_help,
        )
    add_max_files_arg(parser)
    add_force_reindex_arg(parser, flag=spec.force_flag, dest=spec.force_dest)
    add_recreate_collection_arg(parser)
    return parser


__all__ = [
    "IndexerCommandParserSpec",
    "build_indexer_command_parser",
    "build_parser",
]
