"""Qdrant filter builders for retrieval flows."""

from __future__ import annotations

from collections.abc import Sequence

from qdrant_client.http.models import FieldCondition, Filter, MatchValue


def build_child_chunk_filter(
    *,
    hierarchical_enabled: bool,
    hierarchical_use_child_filter: bool,
) -> Filter | None:
    """Build the optional child-only filter for hierarchical retrieval.

    Args:
        hierarchical_enabled: Whether parent-child retrieval mode is enabled overall.
        hierarchical_use_child_filter: Whether the initial query should target child chunks.

    Returns:
        A Qdrant filter that limits results to child chunks, or `None` when the
        caller should search without that restriction.
    """
    if not hierarchical_enabled or not hierarchical_use_child_filter:
        return None
    return Filter(
        must=[
            FieldCondition(
                key="chunk_level",
                match=MatchValue(value="child"),
            )
        ]
    )


def path_allowed(source_path: str, allowed_path_prefixes: Sequence[str]) -> bool:
    """Return whether a retrieval result is allowed by prefix scope.

    Args:
        source_path: Candidate source path to test.
        allowed_path_prefixes: Prefixes allowed for the current retrieval request.

    Returns:
        `True` when the result is in scope, or when no path restrictions are configured.
    """
    if not allowed_path_prefixes:
        return True
    return any(source_path.startswith(prefix) for prefix in allowed_path_prefixes)


__all__ = ["build_child_chunk_filter", "path_allowed"]
