"""Estimate text size and group ordered segments into overlapping chunk windows."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TypeVar


SegmentT = TypeVar("SegmentT")


def estimate_tokens(text: str) -> int:
    """Estimate token count for chunk sizing via cheap whitespace splitting.

    Args:
        text: Input text to size.

    Returns:
        Approximate token count based on whitespace-delimited words.
    """
    return len(text.split())


def sliding_window_chunks_with_overlap(
    segments: Iterable[SegmentT],
    *,
    target_tokens: int,
    overlap_tokens: int,
    get_tokens: Callable[[SegmentT], int],
) -> list[list[SegmentT]]:
    """Group ordered segments into token-targeted windows with overlap carry-forward.

    Args:
        segments: Ordered segment-like items to group.
        target_tokens: Approximate token budget per window.
        overlap_tokens: Token budget to carry forward between adjacent windows.
        get_tokens: Callback that returns the token count for one segment.

    Returns:
        Ordered groups of segments suitable for chunk assembly.
    """
    segments_list = list(segments)
    if not segments_list:
        return []

    grouped_segments: list[list[SegmentT]] = []
    current_segments: list[SegmentT] = []
    current_tokens = 0

    def flush_current() -> list[SegmentT]:
        """Flush the current window and return any overlap-carried segments."""
        nonlocal current_tokens

        if not current_segments:
            return []

        grouped_segments.append(list(current_segments))
        if overlap_tokens <= 0:
            current_tokens = 0
            return []

        carried: list[SegmentT] = []
        carried_tokens = 0
        for segment in reversed(current_segments):
            segment_tokens = get_tokens(segment)
            if carried_tokens + segment_tokens > overlap_tokens and carried:
                break
            carried.append(segment)
            carried_tokens += segment_tokens

        current_tokens = carried_tokens
        return list(reversed(carried))

    for segment in segments_list:
        segment_tokens = get_tokens(segment)
        if not current_segments:
            current_segments = [segment]
            current_tokens = segment_tokens
            continue

        if current_tokens + segment_tokens > target_tokens:
            current_segments = flush_current()

        current_segments.append(segment)
        current_tokens += segment_tokens

    flush_current()
    return grouped_segments


__all__ = ["estimate_tokens", "sliding_window_chunks_with_overlap"]
