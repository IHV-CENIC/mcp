"""Shared persisted state and config-signature helpers for retrieval indexers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


def _iso_utc_now() -> str:
    """Return the current time as an ISO-8601 UTC string.

    Returns:
        The current UTC timestamp encoded with `datetime.isoformat()`.
    """
    return datetime.now(tz=timezone.utc).isoformat()


def load_state(state_path: Path) -> dict[str, Any]:
    """Load an indexer state file, filtering hidden macOS sidecar entries.

    Args:
        state_path: JSON state file tracking prior indexing results.

    Returns:
        The parsed state dictionary, or a default empty state when the file does
        not exist. Any hidden macOS `._*` sidecar paths are removed from `docs`.
    """
    if not state_path.exists():
        return {
            "version": 1,
            "generated_at": _iso_utc_now(),
            "docs": {},
        }

    with state_path.open("r", encoding="utf-8") as handle:
        state = json.load(handle)

    docs = state.get("docs")
    if isinstance(docs, dict):
        state["docs"] = {
            key: value
            for key, value in docs.items()
            if Path(key).name and not Path(key).name.startswith("._")
        }
    return state


def save_state(state_path: Path, state: dict[str, Any]) -> None:
    """Persist indexer state to disk.

    Args:
        state_path: Destination JSON state path.
        state: Mutable state dictionary to stamp and write.
    """
    state["generated_at"] = _iso_utc_now()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def build_index_config(
    *,
    chunk_schema_version: int,
    embedding_model: str,
    extensions: list[str] | None = None,
    extra_fields: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build the persisted config signature for one retrieval indexer.

    Args:
        chunk_schema_version: Schema version for the generated chunk payloads.
        embedding_model: Embedding model identifier used by the indexer.
        extensions: Optional file extensions included in the discovery config.
        extra_fields: Optional additional config fields to persist.

    Returns:
        A normalized config snapshot stored in indexer state.
    """
    config: dict[str, object] = {
        "chunk_schema_version": int(chunk_schema_version),
        "embedding_model": str(embedding_model),
    }
    if extensions is not None:
        config["extensions"] = list(extensions)
    if extra_fields:
        config.update(extra_fields)
    return config


def make_index_config_builder(
    *,
    chunk_schema_version: int,
    embedding_model: str,
    extra_fields: dict[str, object] | None = None,
    include_extensions: bool = True,
) -> Callable[[list[str]], dict[str, object]]:
    """Build one index-config callback for discovery-driven indexer entrypoints.

    Args:
        chunk_schema_version: Schema version for generated chunk payloads.
        embedding_model: Embedding model identifier used by the indexer.
        extra_fields: Optional extra config fields shared by every invocation.
        include_extensions: Whether the callback should persist discovered extensions.

    Returns:
        A callback that builds the current persisted config for a file-extension set.
    """
    shared_extra_fields = dict(extra_fields) if extra_fields else None

    def build_current_config(file_extensions: list[str]) -> dict[str, object]:
        """Return the index-config snapshot for the given file extensions.

        Args:
            file_extensions: Extensions discovered for the current indexer entrypoint.

        Returns:
            The normalized persisted config snapshot for that extension set.
        """
        return build_index_config(
            chunk_schema_version=chunk_schema_version,
            embedding_model=embedding_model,
            extensions=file_extensions if include_extensions else None,
            extra_fields=shared_extra_fields,
        )

    return build_current_config


__all__ = [
    "build_index_config",
    "load_state",
    "make_index_config_builder",
    "save_state",
]
