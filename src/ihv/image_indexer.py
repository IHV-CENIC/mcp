"""Image indexing utilities for Qdrant.

This module indexes images into a Qdrant collection by:

1) Discovering image files under a directory.
2) Extracting text via OCR and/or caption generation.
3) Embedding the resulting text with `fastembed`.
4) Upserting chunk payloads into Qdrant.

It shares state-file and collection-management helpers with the PDF/code
indexers in `ihv.indexing_runtime`.
"""

from __future__ import annotations

from pathlib import Path

from ihv import indexing_runtime
from ihv.chunking import ImageTextChunk, chunk_images
from ihv.file_discovery import iter_files_by_extensions
from ihv.image_extract import extract_image_text
from ihv.qdrant_helpers import (
    build_image_payload_factory,
    upsert_embedded_chunks,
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
        - `FASTEMBED_CACHE_PATH`: Directory used by `fastembed` for model cache.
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
    file_extensions = extensions or [".jpg", ".jpeg", ".png"]
    current_config = indexing_runtime.build_index_config(
        chunk_schema_version=4,
        embedding_model=embedding_model,
        extensions=file_extensions,
        extra_fields={
            "use_ocr": use_ocr,
            "use_caption": use_caption,
        },
    )

    def _index_image_path(
        context: indexing_runtime.IndexingRunContext,
        image_path: Path,
        source_path: str,
        mtime_iso: str,
    ) -> indexing_runtime.IndexingPathResult:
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
            return indexing_runtime.IndexingPathResult(
                status="skipped",
                doc_id=None,
                chunks=0,
                error="No text extracted",
            )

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
            return indexing_runtime.IndexingPathResult(
                status="processed",
                doc_id=None,
                chunks=0,
            )

        doc_id = chunks[0].doc_id
        build_payload = build_image_payload_factory(
            image_url=source_path,
            width=image_text.width,
            height=image_text.height,
            image_format=image_text.format,
        )

        upsert_embedded_chunks(
            client=context.client,
            collection=collection,
            chunks=chunks,
            embedder=context.embedder,
            batch_size=context.embedding_batch_size,
            build_payload=build_payload,
            doc_id=doc_id,
        )
        return indexing_runtime.IndexingPathResult(
            status="processed",
            doc_id=doc_id,
            chunks=len(chunks),
        )

    return indexing_runtime.run_indexer(
        state_path=state_path,
        current_config=current_config,
        qdrant_url=qdrant_url,
        collection=collection,
        embedding_model=embedding_model,
        recreate_collection=recreate_collection,
        paths=iter_files_by_extensions(images_dir, extensions=file_extensions),
        force_reindex=force_reindex,
        max_files=max_files,
        process_path=_index_image_path,
    )
