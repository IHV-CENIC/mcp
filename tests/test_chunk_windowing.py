"""Regression tests for generic chunk-windowing helpers."""

from __future__ import annotations

from ihv.chunk_windowing import estimate_tokens, sliding_window_chunks_with_overlap


def test_estimate_tokens_uses_whitespace_delimited_words() -> None:
    """Estimate empty and repeated-whitespace text consistently."""
    assert estimate_tokens("") == 0
    assert estimate_tokens("one   two\nthree") == 3


def test_sliding_windows_carry_the_requested_overlap() -> None:
    """Carry the final segment of each full window into the next window."""
    segments = ["one", "two", "three", "four"]

    windows = sliding_window_chunks_with_overlap(
        segments,
        target_tokens=2,
        overlap_tokens=1,
        get_tokens=lambda _segment: 1,
    )

    assert windows == [
        ["one", "two"],
        ["two", "three"],
        ["three", "four"],
    ]
