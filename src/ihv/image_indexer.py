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

from ihv import indexing_results, indexing_runtime, indexing_upsert
from ihv.artifact_chunking import chunk_images
from ihv.chunk_models import ImageTextChunk
from ihv.file_discovery import iter_files_by_extensions
from ihv.image_extract import extract_image_text
from ihv.indexer_entrypoint_helpers import (
    TypedIndexerEntrypointRequest,
    run_typed_indexer_entrypoint,
)
from ihv.qdrant_payloads import ImagePayloadFactoryRequest, build_image_payload_factory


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

    def _index_image_path(
        context: indexing_runtime.IndexingRunContext,
        image_path: Path,
        source_path: str,
        mtime_iso: str,
    ) -> indexing_results.IndexingPathResult:
        """Extract text from one image and upsert its chunks into Qdrant."""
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
            return indexing_results.build_skipped_result(error="No text extracted")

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
        build_payload = build_image_payload_factory(
            ImagePayloadFactoryRequest(
                image_url=source_path,
                width=image_text.width,
                height=image_text.height,
                image_format=image_text.format,
            )
        )

        return indexing_upsert.upsert_processed_chunk_result(
            indexing_upsert.ProcessedChunkUpsertRequest(
                context=context,
                collection=collection,
                chunks=chunks,
                build_payload=build_payload,
            )
        )

    return run_typed_indexer_entrypoint(
        TypedIndexerEntrypointRequest(
            root_dir=images_dir,
            extensions=extensions,
            default_extensions=[".jpg", ".jpeg", ".png"],
            state_path=state_path,
            qdrant_url=qdrant_url,
            collection=collection,
            embedding_model=embedding_model,
            recreate_collection=recreate_collection,
            force_reindex=force_reindex,
            max_files=max_files,
            chunk_schema_version=4,
            extra_config_fields={
                "use_ocr": use_ocr,
                "use_caption": use_caption,
            },
            discover_paths=iter_files_by_extensions,
            process_path=_index_image_path,
        )
    )
