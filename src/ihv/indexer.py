"""Index extracted content into Qdrant.

This module contains the main indexing entrypoints used by the repo's scripts.
It supports:

- PDF papers: extract metadata + page text, chunk into parent/child levels, embed,
  and upsert into a Qdrant collection.
- Code files: extract Python symbols, chunk by symbol, embed, and upsert.

State tracking:
    A JSON state file keyed by source path stores mtimes and error status to
    avoid reprocessing unchanged files. Index configuration changes (e.g.
    different chunk sizes or embedding model) will trigger reindex for all files.

Environment variables (optional):
    - `QDRANT_API_KEY`: API key if Qdrant is secured.
    - `FASTEMBED_CACHE_PATH`: Directory used by `fastembed` for model cache.
    - `EMBEDDING_THREADS`: Thread count for `fastembed`.
    - `EMBEDDING_CUDA`: Enable CUDA in `fastembed` ("1"/"true").
    - `EMBEDDING_DEVICE_IDS`: Comma-separated GPU IDs.
    - `EMBEDDING_BATCH_SIZE`: Batch size for embedding.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from ihv.chunking import (
    ChunkRecord,
    CodeSymbolRecord,
    PageRecord,
    chunk_code_symbols,
    chunk_pages,
    iso_utc_from_mtime,
    title_from_source_path,
)
from ihv.code_extract import (
    extract_code_metadata,
    extract_python_symbols,
    iter_code_files,
)
from ihv.pdf_extract import (
    extract_pdf_metadata,
    extract_pdf_pages,
    iter_pdf_files,
)


def _ensure_collection(
    client: QdrantClient,
    *,
    collection: str,
    vector_size: int,
    distance: Distance = Distance.COSINE,
) -> None:
    """Ensure a Qdrant collection exists.

    This is a best-effort helper that creates the collection if it cannot be
    retrieved.

    Args:
        client: Qdrant client.
        collection: Collection name.
        vector_size: Vector dimensionality.
        distance: Distance metric (cosine by default).
    """
    try:
        client.get_collection(collection)
        return
    except Exception:
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(
                size=vector_size,
                distance=distance,
            ),
        )


def _delete_doc_points(
    client: QdrantClient,
    *,
    collection: str,
    doc_id: str,
) -> None:
    """Delete all points for a document from a collection.

    Args:
        client: Qdrant client.
        collection: Collection name.
        doc_id: Document ID to match on payload field `doc_id`.
    """
    client.delete(
        collection_name=collection,
        points_selector=Filter(
            must=[
                FieldCondition(
                    key="doc_id",
                    match=MatchValue(value=doc_id),
                )
            ]
        ),
    )


def _iso_utc_now() -> str:
    """Return the current time as an ISO-8601 UTC string."""
    return datetime.now(tz=timezone.utc).isoformat()


def load_state(state_path: Path) -> dict:
    """Load an indexing state file.

    The state file is a JSON dict containing:
    - `version`: Schema version.
    - `generated_at`: Timestamp of last write.
    - `docs`: Per-source-path metadata (mtime, doc_id, chunks, error, ...).

    Args:
        state_path: Path to state JSON.

    Returns:
        The loaded state dict. If the file does not exist, returns a default
        initialized state.
    """
    if not state_path.exists():
        return {
            "version": 1,
            "generated_at": _iso_utc_now(),
            "docs": {},
        }
    with state_path.open("r", encoding="utf-8") as f:
        state = json.load(f)

    docs = state.get("docs")
    if isinstance(docs, dict):
        state["docs"] = {
            k: v for k, v in docs.items() if Path(k).name and not Path(k).name.startswith("._")
        }
    return state


def save_state(state_path: Path, state: dict) -> None:
    """Persist indexing state to disk.

    Args:
        state_path: Path to state JSON.
        state: State dict to write.
    """
    state["generated_at"] = _iso_utc_now()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.open("w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _build_index_config(
    *,
    embedding_model: str,
    target_tokens: int,
    overlap_tokens: int,
    parent_target_tokens: int | None,
    parent_overlap_tokens: int,
) -> dict:
    """Build the index configuration signature for paper indexing.

    The returned dict is stored in the state file. If it changes between runs,
    the indexer will reprocess all documents.
    """
    # Bump this when chunk schema / payload semantics change.
    chunk_schema_version = 2
    return {
        "chunk_schema_version": chunk_schema_version,
        "embedding_model": str(embedding_model),
        "target_tokens": int(target_tokens),
        "overlap_tokens": int(overlap_tokens),
        "parent_target_tokens": int(parent_target_tokens or 0),
        "parent_overlap_tokens": int(parent_overlap_tokens or 0),
    }


def index_papers(
    *,
    papers_dir: Path,
    qdrant_url: str,
    collection: str,
    embedding_model: str,
    target_tokens: int,
    overlap_tokens: int,
    parent_target_tokens: int | None = None,
    parent_overlap_tokens: int = 0,
    state_path: Path,
    max_files: int | None = None,
    force_reindex: bool = False,
    recreate_collection: bool = False,
) -> dict:
    """Index PDF papers into Qdrant.

    This pipeline:
    - Discovers PDFs in `papers_dir`.
    - Extracts metadata and page text.
    - Chunks into child chunks (and optional parent chunks).
    - Embeds chunk text with `fastembed`.
    - Upserts to Qdrant and records per-file state.

    Args:
        papers_dir: Directory to search for PDFs.
        qdrant_url: Qdrant base URL.
        collection: Qdrant collection name.
        embedding_model: `fastembed` model identifier.
        target_tokens: Target token count for child chunks.
        overlap_tokens: Overlap token count for child chunks.
        parent_target_tokens: If provided (>0), enable parent chunks.
        parent_overlap_tokens: Overlap token count for parent chunks.
        state_path: Path to the JSON state file.
        max_files: Maximum number of files to process.
        force_reindex: Reprocess regardless of mtime/config.
        recreate_collection: Delete and recreate the target collection.

    Returns:
        A dict with processed/skipped/failed counts plus state/collection info.
    """
    state = load_state(state_path)
    docs: dict = state.setdefault("docs", {})

    current_config = _build_index_config(
        embedding_model=embedding_model,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
        parent_target_tokens=parent_target_tokens,
        parent_overlap_tokens=parent_overlap_tokens,
    )
    previous_config = state.get("index_config")
    config_changed = previous_config != current_config
    if config_changed:
        state["index_config"] = current_config
        save_state(state_path, state)

    embedding_threads_env = os.environ.get("EMBEDDING_THREADS", "")
    embedding_threads = (
        int(embedding_threads_env)
        if embedding_threads_env.strip().isdigit() and int(embedding_threads_env) > 0
        else None
    )

    embedding_cuda = os.environ.get("EMBEDDING_CUDA", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    embedding_device_ids_env = os.environ.get("EMBEDDING_DEVICE_IDS", "")
    embedding_device_ids = [
        int(x) for x in embedding_device_ids_env.split(",") if x.strip().isdigit()
    ] or None

    embedding_batch_env = os.environ.get("EMBEDDING_BATCH_SIZE", "")
    embedding_batch_size = (
        int(embedding_batch_env)
        if embedding_batch_env.strip().isdigit() and int(embedding_batch_env) > 0
        else 64
    )

    def _purge_fastembed_optimized_model() -> None:
        """Remove cached optimized ONNX model artifacts.

        This is a targeted workaround for a known `fastembed` failure mode where
        a previously cached optimized model becomes incompatible and triggers an
        INVALID_PROTOBUF/InvalidProtobuf error.
        """
        cache_root = Path(os.environ.get("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache"))
        if not cache_root.exists():
            return
        for optimized in cache_root.rglob("model_optimized.onnx"):
            try:
                optimized.unlink()
            except FileNotFoundError:
                pass

    try:
        embedder = TextEmbedding(
            model_name=embedding_model,
            threads=embedding_threads,
            cuda=embedding_cuda,
            device_ids=embedding_device_ids,
        )
    except Exception as e:
        msg = str(e)
        if "INVALID_PROTOBUF" not in msg and "InvalidProtobuf" not in msg:
            raise
        _purge_fastembed_optimized_model()
        embedder = TextEmbedding(
            model_name=embedding_model,
            threads=embedding_threads,
            cuda=embedding_cuda,
            device_ids=embedding_device_ids,
        )
    qdrant_api_key = os.environ.get("QDRANT_API_KEY")
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

    if recreate_collection:
        try:
            client.delete_collection(collection_name=collection)
        except Exception:
            pass

    processed = 0
    skipped = 0
    failed = 0

    parent_enabled = bool(parent_target_tokens and parent_target_tokens > 0)

    def _assign_parent_chunk_id(
        *,
        child_page_start: int,
        child_page_end: int,
        parents: list[ChunkRecord],
    ) -> str | None:
        """Choose the best parent chunk for a child chunk.

        The heuristic prefers the parent with the highest page-range overlap.
        Ties break toward the smallest parent span (more specific). If no parent
        overlaps, it chooses the closest-by-start.
        """
        if not parents:
            return None

        best_id: str | None = None
        best_overlap = -1
        best_span = 10**9
        for p in parents:
            overlap = min(child_page_end, p.page_end) - max(child_page_start, p.page_start)
            if overlap < 0:
                overlap = 0
            span = (p.page_end - p.page_start) + 1
            if overlap > best_overlap or (overlap == best_overlap and span < best_span):
                best_overlap = overlap
                best_span = span
                best_id = p.chunk_id

        # If nothing overlaps (rare), fall back to the closest-by-start parent.
        if best_overlap <= 0:
            parents_sorted = sorted(parents, key=lambda p: p.page_start)
            for p in parents_sorted:
                if child_page_start <= p.page_end:
                    return p.chunk_id
            return parents_sorted[-1].chunk_id

        return best_id

    def _ensure_collection_once(*, vector_size: int) -> None:
        """Create the collection once per run (lazy initialization)."""
        _ensure_collection(
            client,
            collection=collection,
            vector_size=vector_size,
        )

    for pdf_path in iter_pdf_files(papers_dir):
        if max_files is not None and processed + skipped >= max_files:
            break

        source_path = pdf_path.as_posix()
        mtime = pdf_path.stat().st_mtime
        mtime_iso = iso_utc_from_mtime(mtime)

        prev = docs.get(source_path)
        if (
            not force_reindex
            and not config_changed
            and prev
            and prev.get("mtime") == mtime_iso
            and not prev.get("error")
        ):
            skipped += 1
            continue

        try:
            with pdf_path.open("rb") as f:
                header = f.read(5)
        except Exception as e:
            docs[source_path] = {
                "mtime": mtime_iso,
                "doc_id": None,
                "chunks": 0,
                "error": f"Unreadable file: {type(e).__name__}: {e}",
            }
            failed += 1
            save_state(state_path, state)
            continue

        if not header.startswith(b"%PDF-"):
            docs[source_path] = {
                "mtime": mtime_iso,
                "doc_id": None,
                "chunks": 0,
                "error": "Invalid PDF header (missing %PDF-)",
            }
            failed += 1
            save_state(state_path, state)
            continue

        try:
            meta = extract_pdf_metadata(pdf_path)

            pages = [
                PageRecord(
                    source_path=p.source_path,
                    page_number=p.page_number,
                    text=p.text,
                    title=meta.title,
                    authors=meta.authors,
                    year=meta.year,
                    language=meta.language,
                )
                for p in extract_pdf_pages(pdf_path)
            ]

            child_chunks = chunk_pages(
                pages,
                target_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
                title=meta.title or title_from_source_path(source_path),
                authors=meta.authors,
                year=meta.year,
                language=meta.language,
                last_modified=mtime_iso,
                chunk_id_kind="child",
            )

            parent_chunks: list[ChunkRecord] = []
            if parent_enabled:
                parent_chunks = chunk_pages(
                    pages,
                    target_tokens=int(parent_target_tokens or 0),
                    overlap_tokens=int(parent_overlap_tokens or 0),
                    title=meta.title or title_from_source_path(source_path),
                    authors=meta.authors,
                    year=meta.year,
                    language=meta.language,
                    last_modified=mtime_iso,
                    chunk_id_kind="parent",
                )

            if not child_chunks and not parent_chunks:
                docs[source_path] = {
                    "mtime": mtime_iso,
                    "doc_id": None,
                    "chunks": 0,
                }
                processed += 1
                save_state(state_path, state)
                continue

            vector_size: int | None = None
            collection_ready = False
            doc_id = (
                (parent_chunks[0].doc_id if parent_chunks else None)
                or (child_chunks[0].doc_id if child_chunks else None)
                or None
            )

            def _upsert_chunks(
                *,
                chunks: list[ChunkRecord],
                level: str,
                parents: list[ChunkRecord] | None = None,
            ) -> None:
                """Embed and upsert a set of chunks.

                Args:
                    chunks: Chunks to upsert.
                    level: Chunk level label (e.g., "parent" or "child").
                    parents: Optional parent chunks for parent ID assignment.
                """
                nonlocal vector_size, collection_ready
                if not chunks:
                    return

                for offset in range(0, len(chunks), embedding_batch_size):
                    batch_chunks = chunks[offset: offset + embedding_batch_size]
                    batch_texts = [c.text for c in batch_chunks]
                    batch_vectors = embedder.embed(batch_texts)

                    points: list[PointStruct] = []
                    for chunk, vector_nd in zip(
                        batch_chunks,
                        batch_vectors,
                        strict=True,
                    ):
                        vector = vector_nd.tolist()
                        if vector_size is None:
                            vector_size = len(vector)
                        if not collection_ready:
                            _ensure_collection_once(vector_size=vector_size)
                            if doc_id is not None:
                                _delete_doc_points(
                                    client,
                                    collection=collection,
                                    doc_id=doc_id,
                                )
                            collection_ready = True

                        payload = asdict(chunk)
                        payload.pop("chunk_id", None)
                        payload.setdefault("doc_type", "paper")
                        payload.setdefault(
                            "path",
                            payload.get("source_path", ""),
                        )
                        payload["chunk_level"] = level
                        payload["chunk_target_tokens"] = (
                            int(parent_target_tokens or 0)
                            if level == "parent"
                            else int(target_tokens)
                        )

                        if level == "parent":
                            payload["parent_chunk_id"] = chunk.chunk_id
                        else:
                            parent_id = None
                            if parents:
                                parent_id = _assign_parent_chunk_id(
                                    child_page_start=chunk.page_start,
                                    child_page_end=chunk.page_end,
                                    parents=parents,
                                )
                            payload["parent_chunk_id"] = parent_id

                        points.append(
                            PointStruct(
                                id=chunk.chunk_id,
                                vector=vector,
                                payload=payload,
                            )
                        )

                    if points:
                        client.upsert(
                            collection_name=collection,
                            points=points,
                        )

            # Upsert parents first so child->parent references are resolvable.
            _upsert_chunks(
                chunks=parent_chunks,
                level="parent",
            )
            _upsert_chunks(
                chunks=child_chunks,
                level="child",
                parents=parent_chunks,
            )

            docs[source_path] = {
                "mtime": mtime_iso,
                "doc_id": doc_id,
                "chunks": len(child_chunks),
                "parent_chunks": len(parent_chunks),
            }
            processed += 1
            save_state(state_path, state)
        except Exception as e:
            docs[source_path] = {
                "mtime": mtime_iso,
                "doc_id": None,
                "chunks": 0,
                "error": f"{type(e).__name__}: {e}",
            }
            failed += 1
            save_state(state_path, state)
            continue

    save_state(state_path, state)

    return {
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "state_path": str(state_path),
        "collection": collection,
    }


def index_code_files(
    *,
    repo_root: Path,
    qdrant_url: str,
    collection: str,
    embedding_model: str,
    state_path: Path,
    extensions: list[str] | None = None,
    max_files: int | None = None,
    force_reindex: bool = False,
    recreate_collection: bool = False,
) -> dict:
    """
    Index code files (functions, classes, methods) into Qdrant.

    Args:
        repo_root: Root directory of repository to index
        qdrant_url: Qdrant server URL
        collection: Collection name
        embedding_model: Embedding model name
        state_path: Path to state file
        extensions: File extensions to index (default: [".py"])
        max_files: Maximum files to process
        force_reindex: Force reindex regardless of mtime
        recreate_collection: Delete and recreate collection

    Returns:
        Dict with processed/skipped/failed counts.
    """
    state = load_state(state_path)
    docs: dict = state.setdefault("docs", {})

    current_config = {
        "chunk_schema_version": 3,  # Code symbols version
        "embedding_model": str(embedding_model),
        "extensions": extensions or [".py"],
    }
    previous_config = state.get("index_config")
    config_changed = previous_config != current_config
    if config_changed:
        state["index_config"] = current_config
        save_state(state_path, state)

    # Initialize embedder
    embedding_threads_env = os.environ.get("EMBEDDING_THREADS", "")
    embedding_threads = (
        int(embedding_threads_env)
        if embedding_threads_env.strip().isdigit() and int(embedding_threads_env) > 0
        else None
    )

    embedding_cuda = os.environ.get("EMBEDDING_CUDA", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    embedding_device_ids_env = os.environ.get("EMBEDDING_DEVICE_IDS", "")
    embedding_device_ids = [
        int(x) for x in embedding_device_ids_env.split(",") if x.strip().isdigit()
    ] or None

    embedding_batch_env = os.environ.get("EMBEDDING_BATCH_SIZE", "")
    embedding_batch_size = (
        int(embedding_batch_env)
        if embedding_batch_env.strip().isdigit() and int(embedding_batch_env) > 0
        else 64
    )

    try:
        embedder = TextEmbedding(
            model_name=embedding_model,
            threads=embedding_threads,
            cuda=embedding_cuda,
            device_ids=embedding_device_ids,
        )
    except Exception as e:
        msg = str(e)
        if "INVALID_PROTOBUF" not in msg and "InvalidProtobuf" not in msg:
            raise
        # Retry after purging cache
        cache_root = Path(os.environ.get("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache"))
        if cache_root.exists():
            for optimized in cache_root.rglob("model_optimized.onnx"):
                try:
                    optimized.unlink()
                except FileNotFoundError:
                    pass
        embedder = TextEmbedding(
            model_name=embedding_model,
            threads=embedding_threads,
            cuda=embedding_cuda,
            device_ids=embedding_device_ids,
        )

    qdrant_api_key = os.environ.get("QDRANT_API_KEY")
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

    if recreate_collection:
        try:
            client.delete_collection(collection_name=collection)
        except Exception:
            pass

    processed = 0
    skipped = 0
    failed = 0

    for code_path in iter_code_files(repo_root, extensions=extensions):
        if max_files is not None and processed + skipped >= max_files:
            break

        source_path = code_path.as_posix()
        mtime = code_path.stat().st_mtime
        mtime_iso = iso_utc_from_mtime(mtime)

        prev = docs.get(source_path)
        if (
            not force_reindex
            and not config_changed
            and prev
            and prev.get("mtime") == mtime_iso
            and not prev.get("error")
        ):
            skipped += 1
            continue

        try:
            meta = extract_code_metadata(code_path, repo_root=repo_root)

            # Currently only supports Python
            if meta.language != "python":
                docs[source_path] = {
                    "mtime": mtime_iso,
                    "doc_id": None,
                    "chunks": 0,
                    "error": f"Unsupported language: {meta.language}",
                }
                skipped += 1
                save_state(state_path, state)
                continue

            symbols = extract_python_symbols(code_path, repo_root=repo_root)

            # Convert to CodeSymbolRecord
            symbol_records = [
                CodeSymbolRecord(
                    source_path=s.source_path,
                    language=s.language,
                    module=s.module,
                    symbol_name=s.symbol_name,
                    symbol_type=s.symbol_type,
                    line_start=s.line_start,
                    line_end=s.line_end,
                    text=s.text,
                    repo_path=meta.repo_path,
                )
                for s in symbols
            ]

            chunks = chunk_code_symbols(
                symbol_records,
                last_modified=mtime_iso,
                chunk_id_kind="code",
            )

            if not chunks:
                docs[source_path] = {
                    "mtime": mtime_iso,
                    "doc_id": None,
                    "chunks": 0,
                }
                processed += 1
                save_state(state_path, state)
                continue

            doc_id = chunks[0].doc_id
            vector_size: int | None = None
            collection_ready = False

            # Embed and upsert chunks
            for offset in range(0, len(chunks), embedding_batch_size):
                batch_chunks = chunks[offset: offset + embedding_batch_size]
                batch_texts = [c.text for c in batch_chunks]
                batch_vectors = embedder.embed(batch_texts)

                points: list[PointStruct] = []
                for chunk, vector_nd in zip(batch_chunks, batch_vectors, strict=True):
                    vector = vector_nd.tolist()
                    if vector_size is None:
                        vector_size = len(vector)
                    if not collection_ready:
                        _ensure_collection(
                            client,
                            collection=collection,
                            vector_size=vector_size,
                        )
                        _delete_doc_points(
                            client,
                            collection=collection,
                            doc_id=doc_id,
                        )
                        collection_ready = True

                    payload = asdict(chunk)
                    payload.pop("chunk_id", None)
                    payload.setdefault("doc_type", "code")
                    payload.setdefault("path", payload.get("source_path", ""))

                    # Add code-specific metadata
                    # Extract from title (format: "module.symbol_name")
                    symbol_title = chunk.title or ""
                    if "." in symbol_title:
                        parts = symbol_title.rsplit(".", 1)
                        payload["module"] = parts[0]
                        payload["symbol_name"] = parts[1]
                    else:
                        payload["module"] = ""
                        payload["symbol_name"] = symbol_title

                    # Use page_start/end as line_start/end for code
                    payload["line_start"] = chunk.page_start
                    payload["line_end"] = chunk.page_end

                    points.append(
                        PointStruct(
                            id=chunk.chunk_id,
                            vector=vector,
                            payload=payload,
                        )
                    )

                if points:
                    client.upsert(
                        collection_name=collection,
                        points=points,
                    )

            docs[source_path] = {
                "mtime": mtime_iso,
                "doc_id": doc_id,
                "chunks": len(chunks),
            }
            processed += 1
            save_state(state_path, state)

        except Exception as e:
            docs[source_path] = {
                "mtime": mtime_iso,
                "doc_id": None,
                "chunks": 0,
                "error": f"{type(e).__name__}: {e}",
            }
            failed += 1
            save_state(state_path, state)
            continue

    save_state(state_path, state)

    return {
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "state_path": str(state_path),
        "collection": collection,
    }
