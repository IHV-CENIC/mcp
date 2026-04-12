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
