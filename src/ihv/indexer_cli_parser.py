"""Build shared MCP indexer parsers from typed command specifications."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class IndexerCommandParserSpec:
    """Store command defaults and build a fresh parser for each invocation.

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

    def build_parser(self) -> argparse.ArgumentParser:
        """Build a fresh parser with this command's complete shared argument contract.

        Returns:
            A new parser with source, target, state, and execution options installed.

        Raises:
            ValueError: If extension defaults have no accompanying help text.
        """
        parser = argparse.ArgumentParser(description=self.description)
        _add_path_argument(
            parser,
            self.path_flag,
            default=self.path_default,
            required=self.path_required,
            help_text=self.path_help,
        )
        parser.add_argument(
            "--qdrant-url", default="http://localhost:6333", help="Qdrant server URL"
        )
        parser.add_argument(
            "--collection", default=self.collection_default, help="Qdrant collection name"
        )
        parser.add_argument(
            "--embedding-model",
            default=self.embedding_model_default,
            help="Embedding model name",
        )
        _add_path_argument(
            parser, self.state_flag, default=self.state_default, help_text=self.state_help
        )
        if self.extensions_default is not None:
            if self.extensions_help is None:
                raise ValueError(
                    "extensions_help is required when extensions_default is provided"
                )
            parser.add_argument(
                "--extensions",
                nargs="+",
                default=list(self.extensions_default),
                help=self.extensions_help,
            )
        parser.add_argument(
            "--max-files",
            type=int,
            default=0,
            help="Maximum number of files to index (for testing)",
        )
        parser.add_argument(
            self.force_flag,
            action="store_true",
            dest=self.force_dest,
            help="Force reindex of all files regardless of modification time",
        )
        parser.add_argument(
            "--recreate-collection",
            action="store_true",
            help="Delete and recreate the Qdrant collection",
        )
        return parser


def _add_path_argument(
    parser: argparse.ArgumentParser,
    flag: str,
    *,
    help_text: str,
    default: Path | None = None,
    required: bool = False,
) -> None:
    """Register a source or state path with its required/default policy.

    Args:
        parser: Existing command parser that receives the argument.
        flag: Long option for the path.
        help_text: Help text for the option.
        default: Path used when the option is optional and absent.
        required: Whether the caller must supply the option instead of a default.
    """
    kwargs: dict[str, Any] = {"type": Path, "help": help_text}
    if required:
        kwargs["required"] = True
    else:
        kwargs["default"] = default
    parser.add_argument(flag, **kwargs)


__all__ = ["IndexerCommandParserSpec"]
