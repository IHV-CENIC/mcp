"""Create FastEmbed runtimes and produce dense text vectors."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

from fastembed import TextEmbedding

from ihv.embedding_config import (
    EmbeddingRuntimeConfig as _EmbeddingRuntimeConfig,
    load_embedding_runtime_config as _load_embedding_runtime_config,
)


def _purge_fastembed_optimized_model_cache(cache_root: Path | None = None) -> None:
    """Remove cached optimized ONNX artifacts used by `fastembed`.

    Args:
        cache_root: Optional override for the cache directory.  Defaults to
            the ``FASTEMBED_CACHE_PATH`` environment variable or
            ``/tmp/fastembed_cache``.
    """
    root = cache_root or Path(os.environ.get("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache"))
    if not root.exists():
        return
    for optimized in root.rglob("model_optimized.onnx"):
        try:
            optimized.unlink()
        except FileNotFoundError:
            pass


def create_text_embedder(
    *,
    model_name: str = "BAAI/bge-base-en-v1.5",
    runtime_config: _EmbeddingRuntimeConfig | None = None,
    retry_invalid_protobuf: bool = False,
) -> TextEmbedding:
    """Build a `TextEmbedding`, optionally retrying after cache cleanup.

    Args:
        model_name: `fastembed` model identifier to instantiate.
        runtime_config: Optional pre-built runtime configuration.  When
            ``None``, the config is loaded from environment variables.
        retry_invalid_protobuf: When ``True``, a corrupted ONNX cache is
            purged and instantiation is retried once on ``INVALID_PROTOBUF``
            errors.

    Returns:
        An initialized :class:`fastembed.TextEmbedding` instance.
    """
    config = runtime_config or _load_embedding_runtime_config()
    kwargs = config.text_embedding_kwargs(model_name=model_name)
    try:
        return TextEmbedding(**kwargs)
    except Exception as exc:
        message = str(exc)
        if (
            not retry_invalid_protobuf
            or "INVALID_PROTOBUF" not in message
            and "InvalidProtobuf" not in message
        ):
            raise

    _purge_fastembed_optimized_model_cache()
    return TextEmbedding(**kwargs)


def embed_texts(
    texts: Sequence[str],
    *,
    model_name: str = "BAAI/bge-base-en-v1.5",
) -> list[list[float]]:
    """Embed a sequence of texts into dense vectors.

    Args:
        texts: Input texts to embed.
        model_name: `fastembed` model identifier.

    Returns:
        A list of vectors (one per input text). Each vector is a Python list of
        floats to simplify JSON serialization and downstream usage.
    """
    embedder = TextEmbedding(model_name=model_name)
    vectors = []
    for vector in embedder.embed(texts):
        vectors.append(vector.tolist())
    return vectors


__all__ = ["create_text_embedder", "embed_texts"]
