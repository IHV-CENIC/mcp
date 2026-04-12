"""Embedding helpers built on top of `fastembed`.

These helpers cover both simple text embedding and the shared runtime
configuration used by the repo's indexers and MCP server.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Sequence, TypedDict, cast

from fastembed import TextEmbedding

from ihv.env_helpers import parse_bool


class TextEmbeddingKwargs(TypedDict):
    """Keyword arguments forwarded to `fastembed.TextEmbedding`."""

    model_name: str
    threads: int | None
    cuda: bool
    device_ids: list[int] | None


def _parse_positive_int(raw_value: str) -> int | None:
    stripped = raw_value.strip()
    if stripped.isdigit():
        parsed = int(stripped)
        if parsed > 0:
            return parsed
    return None


def _parse_device_ids(raw_value: str) -> tuple[int, ...] | None:
    device_ids = tuple(int(item) for item in raw_value.split(",") if item.strip().isdigit())
    return device_ids or None


@dataclass(frozen=True)
class EmbeddingRuntimeConfig:
    """Runtime knobs shared by embedding-heavy code paths."""

    threads: int | None = None
    cuda: bool = False
    device_ids: tuple[int, ...] | None = None
    batch_size: int = 64

    def text_embedding_kwargs(self, *, model_name: str) -> TextEmbeddingKwargs:
        """Build keyword arguments for `fastembed.TextEmbedding`."""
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
    """Read shared embedding runtime settings from environment variables."""
    return EmbeddingRuntimeConfig(
        threads=_parse_positive_int(os.environ.get("EMBEDDING_THREADS", "")),
        cuda=parse_bool(os.environ.get("EMBEDDING_CUDA"), default=False),
        device_ids=_parse_device_ids(os.environ.get("EMBEDDING_DEVICE_IDS", "")),
        batch_size=(
            _parse_positive_int(os.environ.get("EMBEDDING_BATCH_SIZE", ""))
            or default_batch_size
        ),
    )


def purge_fastembed_optimized_model_cache(cache_root: Path | None = None) -> None:
    """Remove cached optimized ONNX artifacts used by `fastembed`."""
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
    """Build a `TextEmbedding`, optionally retrying after cache cleanup."""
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


def embed_texts_batched(
    texts: Sequence[str],
    *,
    batch_size: int = 32,
    model_name: str = "BAAI/bge-base-en-v1.5",
) -> Iterable[list[list[float]]]:
    """Embed texts in batches.

    This yields batches to keep peak memory usage lower for large corpora.

    Args:
        texts: Input texts to embed.
        batch_size: Maximum number of texts per batch.
        model_name: `fastembed` model identifier.

    Yields:
        Lists of vectors, one list per batch.
    """
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        yield embed_texts(batch, model_name=model_name)
