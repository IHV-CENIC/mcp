"""Helpers for reading newline-delimited JSON object records."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


JsonRecord = dict[str, Any]


def iter_jsonl_records(path: Path) -> Iterator[JsonRecord]:
    """Yield object records from ``path`` while ignoring blank JSONL lines."""
    with path.open("r", encoding="utf-8") as record_file:
        for line_number, line in enumerate(record_file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number} JSONL record must be an object")
            yield record


def load_jsonl_records(path: Path) -> list[JsonRecord]:
    """Load all object records from ``path`` into a list."""
    return list(iter_jsonl_records(path))
