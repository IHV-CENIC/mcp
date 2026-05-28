"""Shared helpers for parsing environment-driven configuration values."""

from __future__ import annotations


TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}
FALSY_ENV_VALUES = {"0", "false", "no", "off"}


def parse_bool(raw_value: str | None, *, default: bool) -> bool:
    """Parse a boolean-like environment value.

    Args:
        raw_value: Raw environment value to interpret. Missing and unrecognized values fall
            back to ``default``.
        default: Value to return when ``raw_value`` is missing or not a recognized boolean
            token.

    Returns:
        ``True`` for truthy tokens, ``False`` for falsy tokens, or ``default`` when the input
        does not match either set.
    """
    normalized = (raw_value or "").strip().lower()
    if normalized in TRUTHY_ENV_VALUES:
        return True
    if normalized in FALSY_ENV_VALUES:
        return False
    return default


def parse_int(
    raw_value: str | None,
    *,
    default: int,
    allow_float: bool = False,
) -> int:
    """Parse an integer-like environment value.

    Args:
        raw_value: Raw environment value to parse.
        default: Value to return when ``raw_value`` is missing.
        allow_float: Whether to accept float-like input and truncate it through ``int()``.

    Returns:
        The parsed integer value, or ``default`` when ``raw_value`` is ``None``.

    Raises:
        ValueError: Raised when ``raw_value`` cannot be parsed as an integer-like value.
        OverflowError: Raised when ``allow_float`` is enabled and the intermediate float cannot
            be converted to an integer.
    """
    if raw_value is None:
        return default
    return int(float(raw_value)) if allow_float else int(raw_value)


def parse_float(raw_value: str | None, *, default: float) -> float:
    """Parse a float-like environment value.

    Args:
        raw_value: Raw environment value to parse.
        default: Value to return when ``raw_value`` is missing.

    Returns:
        The parsed floating-point value, or ``default`` when ``raw_value`` is ``None``.

    Raises:
        ValueError: Raised when ``raw_value`` cannot be parsed as a float.
    """
    if raw_value is None:
        return default
    return float(raw_value)


def parse_csv(raw_value: str | None) -> tuple[str, ...]:
    """Parse a comma-separated environment value into stripped items.

    Args:
        raw_value: Raw comma-separated string.

    Returns:
        A tuple of non-empty, trimmed items. Empty segments are discarded.
    """
    return tuple(item.strip() for item in (raw_value or "").split(",") if item.strip())


def parse_positive_int(raw_value: str | None) -> int | None:
    """Parse a positive integer and collapse invalid input to ``None``.

    Args:
        raw_value: Raw environment value to parse.

    Returns:
        The parsed positive integer when the input is a digit-only string greater than zero;
        otherwise ``None``.
    """
    stripped = (raw_value or "").strip()
    if stripped.isdigit():
        parsed = int(stripped)
        if parsed > 0:
            return parsed
    return None


def parse_csv_ints(raw_value: str | None) -> tuple[int, ...] | None:
    """Parse a comma-separated list of integers.

    Args:
        raw_value: Raw comma-separated string to parse.

    Returns:
        A tuple of integer values parsed from digit-only items, or ``None`` when no valid
        integers remain after filtering.
    """
    parsed = tuple(int(item) for item in parse_csv(raw_value) if item.isdigit())
    return parsed or None


__all__ = [
    "FALSY_ENV_VALUES",
    "TRUTHY_ENV_VALUES",
    "parse_bool",
    "parse_csv",
    "parse_csv_ints",
    "parse_float",
    "parse_int",
    "parse_positive_int",
]
