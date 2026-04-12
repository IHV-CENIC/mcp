"""Shared helpers for parsing environment-driven configuration values."""

from __future__ import annotations


TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}
FALSY_ENV_VALUES = {"0", "false", "no", "off"}


def parse_bool(raw_value: str | None, *, default: bool) -> bool:
    """Parse a boolean-like environment value while preserving a default fallback."""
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
    """Parse an integer-like value while preserving a default for missing input."""
    if raw_value is None:
        return default
    return int(float(raw_value)) if allow_float else int(raw_value)


def parse_float(raw_value: str | None, *, default: float) -> float:
    """Parse a float-like value while preserving a default for missing input."""
    if raw_value is None:
        return default
    return float(raw_value)


def parse_csv(raw_value: str | None) -> tuple[str, ...]:
    """Parse a comma-separated value into stripped items."""
    return tuple(item.strip() for item in (raw_value or "").split(",") if item.strip())


def parse_positive_int(raw_value: str | None) -> int | None:
    """Parse a positive integer, collapsing missing or invalid values to `None`."""
    stripped = (raw_value or "").strip()
    if stripped.isdigit():
        parsed = int(stripped)
        if parsed > 0:
            return parsed
    return None


def parse_csv_ints(raw_value: str | None) -> tuple[int, ...] | None:
    """Parse a comma-separated integer list, dropping invalid items."""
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
