"""Regression tests for reusable MCP indexer CLI argument helpers."""

from __future__ import annotations

import argparse

from ihv.indexer_artifact_arguments import (
    add_chunking_args,
    add_toggle_arg_pair,
)


def test_toggle_and_chunking_arguments_keep_defaults_and_overrides() -> None:
    """Register paired toggles and chunk settings on one parser."""
    parser = argparse.ArgumentParser()
    add_chunking_args(parser, target_default=100, overlap_default=20)
    add_toggle_arg_pair(
        parser,
        enabled_flag="--use-feature",
        disabled_flag="--no-feature",
        dest="use_feature",
        default=True,
        enabled_help="Enable feature",
        disabled_help="Disable feature",
    )

    defaults = parser.parse_args([])
    overrides = parser.parse_args(
        ["--target-tokens", "200", "--overlap-tokens", "30", "--no-feature"]
    )

    assert (defaults.target_tokens, defaults.overlap_tokens, defaults.use_feature) == (
        100,
        20,
        True,
    )
    assert (
        overrides.target_tokens,
        overrides.overlap_tokens,
        overrides.use_feature,
    ) == (
        200,
        30,
        False,
    )
