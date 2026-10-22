"""Register artifact-specific chunking and extraction toggles for indexer commands."""

from __future__ import annotations

import argparse


def add_chunking_args(
    parser: argparse.ArgumentParser,
    *,
    target_default: int,
    overlap_default: int,
) -> None:
    """Register token target and overlap controls on the provided parser.

    Args:
        parser: Existing command parser that receives both options.
        target_default: Default target token count.
        overlap_default: Default token overlap between adjacent chunks.
    """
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
    """Register optional parent chunk target and overlap controls.

    Args:
        parser: Existing command parser that receives both parent options.
        target_default: Default parent target token count.
        overlap_default: Default token overlap between parent chunks.
    """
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
    """Register enable and disable flags for one shared namespace field.

    Args:
        parser: Existing command parser that receives both flags.
        enabled_flag: Option that stores True in the namespace field.
        disabled_flag: Option that stores False in the same field.
        dest: Shared namespace field name.
        default: Value used when neither flag appears.
        enabled_help: Help text for the enable flag.
        disabled_help: Help text for the disable flag.
    """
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


__all__ = ["add_chunking_args", "add_parent_chunking_args", "add_toggle_arg_pair"]
