"""Embedding helpers built on top of `fastembed`.

These helpers cover both simple text embedding and the shared runtime
configuration used by the repo's indexers and MCP server.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Sequence, TypedDict, cast

from fastembed import TextEmbedding

from ihv.env_helpers import parse_bool, parse_csv_ints, parse_positive_int


class TextEmbeddingKwargs(TypedDict):
    """Keyword arguments forwarded to `fastembed.TextEmbedding`."""

    model_name: str
    threads: int | None
    cuda: bool
    device_ids: list[int] | None


@dataclass(frozen=True)
class EmbeddingRuntimeConfig:
    """Runtime knobs shared by embedding-heavy code paths.

    Attributes:
        threads: Optional thread count override forwarded to `fastembed`.
        cuda: Whether to request CUDA-backed embeddings.
        device_ids: Optional GPU IDs forwarded to `fastembed`.
        batch_size: Default embedding batch size for indexers and server code.
    """

    threads: int | None = None
    cuda: bool = False
    device_ids: tuple[int, ...] | None = None
    batch_size: int = 64

    def text_embedding_kwargs(self, *, model_name: str) -> TextEmbeddingKwargs:
        """Build keyword arguments for `fastembed.TextEmbedding`.

        Args:
            model_name: Embedding model identifier to instantiate.

        Returns:
            Keyword arguments ready to unpack into `fastembed.TextEmbedding`.
        """
        kwargs: TextEmbeddingKwargs = cast(
            TextEmbeddingKwargs,
            {
                "model_name": model_name,
                "threads": self.threads,
                "cuda": self.cuda,
                "device_ids": (list(self.device_ids) if self.device_ids is not None else None),
            },
        )
        return kwargs


def load_embedding_runtime_config(*, default_batch_size: int = 64) -> EmbeddingRuntimeConfig:
    """Read shared embedding runtime settings from environment variables.

    Args:
        default_batch_size: Fallback batch size when ``EMBEDDING_BATCH_SIZE``
            is unset or invalid.

    Returns:
        A populated :class:`EmbeddingRuntimeConfig` reflecting the current
        environment.
    """
    return EmbeddingRuntimeConfig(
        threads=parse_positive_int(os.environ.get("EMBEDDING_THREADS")),
        cuda=parse_bool(os.environ.get("EMBEDDING_CUDA"), default=False),
        device_ids=parse_csv_ints(os.environ.get("EMBEDDING_DEVICE_IDS")),
        batch_size=(
            parse_positive_int(os.environ.get("EMBEDDING_BATCH_SIZE")) or default_batch_size
        ),
    )


def purge_fastembed_optimized_model_cache(cache_root: Path | None = None) -> None:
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
    runtime_config: EmbeddingRuntimeConfig | None = None,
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
    config = runtime_config or load_embedding_runtime_config()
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

    purge_fastembed_optimized_model_cache()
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
