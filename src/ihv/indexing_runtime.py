"""Shared state and runtime helpers for retrieval indexers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from ihv.chunking import iso_utc_from_mtime
from ihv.embeddings import create_text_embedder, load_embedding_runtime_config
from ihv.qdrant_helpers import build_qdrant_client, recreate_collection_if_requested


def _iso_utc_now() -> str:
    """Return the current time as an ISO-8601 UTC string."""
    return datetime.now(tz=timezone.utc).isoformat()


def load_state(state_path: Path) -> dict[str, Any]:
    """Load an indexer state file, filtering hidden macOS sidecar entries."""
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
    """Persist indexer state to disk."""
    state["generated_at"] = _iso_utc_now()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


@dataclass
class IndexingRunContext:
    """Shared runtime state for a single indexer invocation."""

    state_path: Path
    state: dict[str, Any]
    docs: dict[str, Any]
    config_changed: bool
    embedder: Any
    embedding_batch_size: int
    client: Any


@dataclass(frozen=True)
class IndexingPathResult:
    """Result of indexing one discovered source path."""

    status: Literal["processed", "skipped", "failed"]
    doc_id: str | None
    chunks: int
    error: str | None = None
    extra_fields: dict[str, object] | None = None


def build_index_config(
    *,
    chunk_schema_version: int,
    embedding_model: str,
    extensions: list[str] | None = None,
    extra_fields: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build the persisted config signature for one retrieval indexer."""
    config: dict[str, object] = {
        "chunk_schema_version": int(chunk_schema_version),
        "embedding_model": str(embedding_model),
    }
    if extensions is not None:
        config["extensions"] = list(extensions)
    if extra_fields:
        config.update(extra_fields)
    return config


def build_indexing_context(
    *,
    state_path: Path,
    current_config: dict[str, Any],
    qdrant_url: str,
    collection: str,
    embedding_model: str,
    recreate_collection: bool,
) -> IndexingRunContext:
    """Prepare shared state, embedder, and Qdrant client for an indexer run."""
    state = load_state(state_path)
    docs = state.get("docs")
    if not isinstance(docs, dict):
        docs = {}
        state["docs"] = docs

    previous_config = state.get("index_config")
    config_changed = previous_config != current_config
    if config_changed:
        state["index_config"] = current_config
        save_state(state_path, state)

    embedding_config = load_embedding_runtime_config()
    embedder = create_text_embedder(
        model_name=embedding_model,
        runtime_config=embedding_config,
        retry_invalid_protobuf=True,
    )
    client = build_qdrant_client(qdrant_url=qdrant_url)
    recreate_collection_if_requested(
        client,
        collection=collection,
        recreate_collection=recreate_collection,
    )

    return IndexingRunContext(
        state_path=state_path,
        state=state,
        docs=docs,
        config_changed=config_changed,
        embedder=embedder,
        embedding_batch_size=embedding_config.batch_size,
        client=client,
    )


def should_skip_indexing_path(
    context: IndexingRunContext,
    *,
    source_path: str,
    mtime_iso: str,
    force_reindex: bool,
) -> bool:
    """Return whether an unchanged source can be skipped for this run."""
    previous = context.docs.get(source_path)
    return (
        not force_reindex
        and not context.config_changed
        and isinstance(previous, dict)
        and previous.get("mtime") == mtime_iso
        and not previous.get("error")
    )


def persist_doc_state(
    context: IndexingRunContext,
    *,
    source_path: str,
    mtime_iso: str,
    doc_id: str | None,
    chunks: int,
    error: str | None = None,
    extra_fields: dict[str, object] | None = None,
) -> None:
    """Write one document's state entry and persist the state file."""
    doc_state: dict[str, object] = {
        "mtime": mtime_iso,
        "doc_id": doc_id,
        "chunks": chunks,
    }
    if extra_fields:
        doc_state.update(extra_fields)
    if error is not None:
        doc_state["error"] = error

    context.docs[source_path] = doc_state
    save_state(context.state_path, context.state)


def run_indexing_loop(
    context: IndexingRunContext,
    *,
    paths: Iterable[Path],
    force_reindex: bool,
    max_files: int | None,
    process_path: Callable[[Path, str, str], IndexingPathResult],
) -> dict[str, int]:
    """Run the shared per-file indexing loop for one indexer invocation."""
    processed = 0
    skipped = 0
    failed = 0

    for path in paths:
        if max_files is not None and processed + skipped >= max_files:
            break

        source_path = path.as_posix()
        mtime_iso = iso_utc_from_mtime(path.stat().st_mtime)

        if should_skip_indexing_path(
            context,
            source_path=source_path,
            mtime_iso=mtime_iso,
            force_reindex=force_reindex,
        ):
            skipped += 1
            continue

        try:
            result = process_path(path, source_path, mtime_iso)
        except Exception as exc:
            persist_doc_state(
                context,
                source_path=source_path,
                mtime_iso=mtime_iso,
                doc_id=None,
                chunks=0,
                error=f"{type(exc).__name__}: {exc}",
            )
            failed += 1
            continue

        if result.status == "failed" and result.error is None:
            raise ValueError("failed indexing results require an error message")

        persist_doc_state(
            context,
            source_path=source_path,
            mtime_iso=mtime_iso,
            doc_id=result.doc_id,
            chunks=result.chunks,
            error=result.error,
            extra_fields=result.extra_fields,
        )

        if result.status == "processed":
            processed += 1
        elif result.status == "skipped":
            skipped += 1
        elif result.status == "failed":
            failed += 1
        else:
            raise ValueError(f"unknown indexing status: {result.status}")

    save_state(context.state_path, context.state)
    return {
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
    }


def run_indexer(
    *,
    state_path: Path,
    current_config: dict[str, Any],
    qdrant_url: str,
    collection: str,
    embedding_model: str,
    recreate_collection: bool,
    paths: Iterable[Path],
    force_reindex: bool,
    max_files: int | None,
    process_path: Callable[[IndexingRunContext, Path, str, str], IndexingPathResult],
) -> dict[str, object]:
    """Run a full indexing entrypoint using the shared setup and loop helpers."""
    context = build_indexing_context(
        state_path=state_path,
        current_config=current_config,
        qdrant_url=qdrant_url,
        collection=collection,
        embedding_model=embedding_model,
        recreate_collection=recreate_collection,
    )

    counts = run_indexing_loop(
        context,
        paths=paths,
        force_reindex=force_reindex,
        max_files=max_files,
        process_path=lambda path, source_path, mtime_iso: process_path(
            context,
            path,
            source_path,
            mtime_iso,
        ),
    )
    return {
        **counts,
        "state_path": str(state_path),
        "collection": collection,
    }
