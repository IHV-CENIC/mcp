"""Shared CLI helpers for the operator-facing indexer entrypoints."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
MCP_SRC = REPO_ROOT / "mcp" / "src"

if str(MCP_SRC) not in sys.path:
    sys.path.insert(0, str(MCP_SRC))


def build_parser(description: str) -> argparse.ArgumentParser:
    """Return a shared parser shell for indexer entrypoints."""
    return argparse.ArgumentParser(description=description)


def add_path_arg(
    parser: argparse.ArgumentParser,
    flag: str,
    *,
    help_text: str,
    default: Path | None = None,
    required: bool = False,
) -> None:
    """Add a path-valued argument with either a default or a required marker."""
    kwargs: dict[str, Any] = {"type": Path, "help": help_text}
    if required:
        kwargs["required"] = True
    else:
        kwargs["default"] = default
    parser.add_argument(flag, **kwargs)


def add_qdrant_url_arg(parser: argparse.ArgumentParser) -> None:
    """Add the common Qdrant endpoint argument."""
    parser.add_argument(
        "--qdrant-url",
        default="http://localhost:6333",
        help="Qdrant server URL",
    )


def add_collection_arg(parser: argparse.ArgumentParser, *, default: str) -> None:
    """Add the common collection argument."""
    parser.add_argument(
        "--collection",
        default=default,
        help="Qdrant collection name",
    )


def add_embedding_model_arg(
    parser: argparse.ArgumentParser,
    *,
    default: str,
) -> None:
    """Add the common embedding model argument."""
    parser.add_argument(
        "--embedding-model",
        default=default,
        help="Embedding model name",
    )


def add_state_path_arg(
    parser: argparse.ArgumentParser,
    *,
    flag: str,
    default: Path,
    help_text: str,
) -> None:
    """Add the common state file argument."""
    add_path_arg(parser, flag, default=default, help_text=help_text)


def add_extensions_arg(
    parser: argparse.ArgumentParser,
    *,
    default: list[str],
    help_text: str,
) -> None:
    """Add the common extensions argument."""
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=list(default),
        help=help_text,
    )


def add_max_files_arg(parser: argparse.ArgumentParser) -> None:
    """Add the shared optional max-files argument."""
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Maximum number of files to index (for testing)",
    )


def add_force_reindex_arg(
    parser: argparse.ArgumentParser,
    *,
    flag: str = "--force-reindex",
    dest: str = "force_reindex",
) -> None:
    """Add the common force-reindex toggle."""
    parser.add_argument(
        flag,
        action="store_true",
        dest=dest,
        help="Force reindex of all files regardless of modification time",
    )


def add_recreate_collection_arg(parser: argparse.ArgumentParser) -> None:
    """Add the common recreate-collection toggle."""
    parser.add_argument(
        "--recreate-collection",
        action="store_true",
        help="Delete and recreate the Qdrant collection",
    )


def add_chunking_args(
    parser: argparse.ArgumentParser,
    *,
    target_default: int,
    overlap_default: int,
) -> None:
    """Add the common chunk target/overlap arguments."""
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=target_default,
        help="Target tokens per chunk",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=overlap_default,
        help="Overlap tokens between adjacent chunks",
    )


def add_parent_chunking_args(
    parser: argparse.ArgumentParser,
    *,
    target_default: int = 0,
    overlap_default: int = 0,
) -> None:
    """Add the optional hierarchical parent-chunk arguments."""
    parser.add_argument(
        "--parent-target-tokens",
        type=int,
        default=target_default,
        help="If >0, also index parent chunks for hierarchical retrieval.",
    )
    parser.add_argument(
        "--parent-overlap-tokens",
        type=int,
        default=overlap_default,
    )


def add_toggle_arg_pair(
    parser: argparse.ArgumentParser,
    *,
    enabled_flag: str,
    disabled_flag: str,
    dest: str,
    default: bool,
    enabled_help: str,
    disabled_help: str,
) -> None:
    """Add paired enable/disable flags that share a destination."""
    parser.add_argument(
        enabled_flag,
        action="store_true",
        dest=dest,
        default=default,
        help=enabled_help,
    )
    parser.add_argument(
        disabled_flag,
        action="store_false",
        dest=dest,
        help=disabled_help,
    )


def positive_int_or_none(value: int | None) -> int | None:
    """Return positive integers unchanged and collapse non-positive values to None."""
    if value is None or value <= 0:
        return None
    return value


def print_index_summary(
    result: Mapping[str, Any],
    *,
    style: str,
    label: str,
    include_failed: bool = True,
) -> None:
    """Print a normalized indexing summary for CLI entrypoints."""
    if style == "single-line":
        parts = [
            f"processed={result['processed']}",
            f"skipped={result['skipped']}",
        ]
        if include_failed and "failed" in result:
            parts.append(f"failed={result['failed']}")
        parts.extend(
            [
                f"collection={result['collection']}",
                f"state={result['state_path']}",
            ]
        )
        print(f"{label}: {', '.join(parts)}")
        return

    if style == "multiline":
        print()
        print(f"{label}:")
        print(f"  Processed: {result['processed']}")
        print(f"  Skipped: {result['skipped']}")
        if include_failed and "failed" in result:
            print(f"  Failed: {result['failed']}")
        print(f"  State: {result['state_path']}")
        print(f"  Collection: {result['collection']}")
        return

    raise ValueError(f"Unsupported summary style: {style}")


__all__ = [
    "MCP_SRC",
    "REPO_ROOT",
    "add_chunking_args",
    "add_collection_arg",
    "add_embedding_model_arg",
    "add_extensions_arg",
    "add_force_reindex_arg",
    "add_max_files_arg",
    "add_parent_chunking_args",
    "add_path_arg",
    "add_qdrant_url_arg",
    "add_recreate_collection_arg",
    "add_state_path_arg",
    "add_toggle_arg_pair",
    "build_parser",
    "positive_int_or_none",
    "print_index_summary",
]
