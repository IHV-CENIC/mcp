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

from dataclasses import dataclass
from pathlib import Path

from ihv import indexing_results, indexing_upsert
from ihv.indexing_progress import IndexingRunContext
from ihv.artifact_chunking import chunk_images
from ihv.chunk_models import ImageTextChunk
from ihv.file_discovery import iter_files_by_extensions
from ihv.image_text import extract_image_text
from ihv.indexer_entrypoint_helpers import (
    IndexerRunSettings,
    TypedIndexerEntrypointRequest,
    run_typed_indexer_entrypoint,
)
from ihv.qdrant_payload_factories import (
    ImagePayloadFactoryRequest,
    build_image_payload_factory,
)


@dataclass(frozen=True)
class ImageIndexRequest:
    """Configure extraction and indexing for one image-directory run.

    Args:
        run: Shared source, Qdrant target, and incremental execution settings.
        use_ocr: Whether to extract text from each image with OCR.
        use_caption: Whether to add a generated image caption.
    """

    run: IndexerRunSettings
    use_ocr: bool = True
    use_caption: bool = False


def index_images(request: ImageIndexRequest) -> dict[str, object]:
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
        request: Shared run settings plus image text-extraction policy.

    Returns:
        A dict with `processed`, `skipped`, `failed`, plus state/collection info.
    """

    def _index_image_path(
        context: IndexingRunContext,
        image_path: Path,
        source_path: str,
        mtime_iso: str,
    ) -> indexing_results.IndexingPathResult:
        """Extract text from one image and upsert its chunks into Qdrant.

        Args:
            context: Shared indexing runtime with the embedder and Qdrant client.
            image_path: Local image being processed.
            source_path: Stable source identifier recorded in the payload.
            mtime_iso: Last-modified timestamp used for incremental state.

        Returns:
            Processed or skipped result for the image path.
        """
        image_text = extract_image_text(
            image_path,
            use_ocr=request.use_ocr,
            use_caption=request.use_caption,
        )

        text_parts = []
        if image_text.ocr_text:
            text_parts.append(image_text.ocr_text)
        if image_text.caption:
            text_parts.append(f"Caption: {image_text.caption}")

        combined_text = "\n\n".join(text_parts).strip()
        if not combined_text:
            return indexing_results.build_unprocessed_result(
                status="skipped",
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
                collection=request.run.collection,
                chunks=chunks,
                build_payload=build_payload,
            )
        )

    return run_typed_indexer_entrypoint(
        TypedIndexerEntrypointRequest(
            run=request.run,
            default_extensions=[".jpg", ".jpeg", ".png"],
            chunk_schema_version=4,
            extra_config_fields={
                "use_ocr": request.use_ocr,
                "use_caption": request.use_caption,
            },
            discover_paths=iter_files_by_extensions,
            process_path=_index_image_path,
        )
    )


__all__ = ["ImageIndexRequest", "index_images"]
