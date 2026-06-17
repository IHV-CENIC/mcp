"""Qdrant filter builders for retrieval flows."""

from __future__ import annotations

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


__all__ = ["build_child_chunk_filter"]
