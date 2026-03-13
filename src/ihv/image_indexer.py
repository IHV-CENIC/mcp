"""Image indexing utilities for Qdrant.

This module indexes images into a Qdrant collection by:

1) Discovering image files under a directory.
2) Extracting text via OCR and/or caption generation.
3) Embedding the resulting text with `fastembed`.
4) Upserting chunk payloads into Qdrant.

It shares state-file and collection-management helpers with the PDF/code
indexers in `ihv.indexer`.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct

from ihv.chunking import ImageTextChunk, chunk_images, iso_utc_from_mtime
from ihv.image_extract import extract_image_text, iter_image_files
from ihv.indexer import (
    _delete_doc_points,
    _ensure_collection,
    load_state,
    save_state,
)


def index_images(
    *,
    images_dir: Path,
    qdrant_url: str,
    collection: str,
    embedding_model: str,
    state_path: Path,
    extensions: list[str] | None = None,
    use_ocr: bool = True,
    use_caption: bool = False,
    max_files: int | None = None,
    force_reindex: bool = False,
    recreate_collection: bool = False,
) -> dict:
    """Index image files into Qdrant using OCR and/or captions.

    This function maintains a JSON state file keyed by source path to avoid
    reprocessing unchanged files unless configuration changes.

    Environment variables (optional):
        - `QDRANT_API_KEY`: API key if Qdrant is secured.
        - `EMBEDDING_THREADS`: Thread count for `fastembed`.
        - `EMBEDDING_CUDA`: Enable CUDA in `fastembed` ("1"/"true").
        - `EMBEDDING_DEVICE_IDS`: Comma-separated GPU IDs.
        - `EMBEDDING_BATCH_SIZE`: Batch size for embedding.

    Args:
        images_dir: Directory containing images.
        qdrant_url: Qdrant base URL.
        collection: Qdrant collection name.
        embedding_model: `fastembed` model identifier.
        state_path: Path to the JSON state file.
        extensions: Restrict to specific image extensions.
        use_ocr: Whether to extract OCR text.
        use_caption: Whether to add generated captions.
        max_files: Maximum number of files to process.
        force_reindex: Reprocess regardless of file modification times.
        recreate_collection: Delete and recreate the target collection.

    Returns:
        A dict with `processed`, `skipped`, `failed`, plus state/collection info.
    """
    state = load_state(state_path)
    docs: dict = state.setdefault("docs", {})

    current_config = {
        "chunk_schema_version": 4,
        "embedding_model": str(embedding_model),
        "extensions": extensions or [".jpg", ".jpeg", ".png"],
        "use_ocr": use_ocr,
        "use_caption": use_caption,
    }
    previous_config = state.get("index_config")
    config_changed = previous_config != current_config
    if config_changed:
        state["index_config"] = current_config
        save_state(state_path, state)

    # Initialize embedder (same pattern as other indexers)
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

    for image_path in iter_image_files(images_dir, extensions=extensions):
        if max_files is not None and processed + skipped >= max_files:
            break

        source_path = image_path.as_posix()
        mtime = image_path.stat().st_mtime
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
            image_text = extract_image_text(
                image_path,
                use_ocr=use_ocr,
                use_caption=use_caption,
            )

            text_parts = []
            if image_text.ocr_text:
                text_parts.append(image_text.ocr_text)
            if image_text.caption:
                text_parts.append(f"Caption: {image_text.caption}")

            combined_text = "\n\n".join(text_parts).strip()

            if not combined_text:
                docs[source_path] = {
                    "mtime": mtime_iso,
                    "doc_id": None,
                    "chunks": 0,
                    "error": "No text extracted",
                }
                skipped += 1
                save_state(state_path, state)
                continue

            image_chunk = ImageTextChunk(
                source_path=source_path,
                text=combined_text,
                width=image_text.width,
                height=image_text.height,
                format=image_text.format,
                image_url=source_path,
            )

            chunks = chunk_images(
                [image_chunk],
                last_modified=mtime_iso,
                chunk_id_kind="image",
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
                    payload.setdefault("doc_type", "image")
                    payload.setdefault("path", payload.get("source_path", ""))
                    payload["image_url"] = source_path
                    payload["width"] = image_text.width
                    payload["height"] = image_text.height
                    payload["format"] = image_text.format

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
