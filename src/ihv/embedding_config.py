"""Own environment-backed runtime configuration for text embeddings."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import TypedDict, cast

from common.config.environment import (
    parse_bool as _parse_bool,
    parse_csv_ints as _parse_csv_ints,
    parse_positive_int as _parse_positive_int,
)


class _TextEmbeddingKwargs(TypedDict):
    """Keyword arguments passed to ``fastembed.TextEmbedding``."""

    model_name: str
    threads: int | None
    cuda: bool
    device_ids: list[int] | None


@dataclass(frozen=True)
class EmbeddingRuntimeConfig:
    """Runtime knobs shared by embedding-heavy code paths.

    Attributes:
        threads: Optional thread count override forwarded to ``fastembed``.
        cuda: Whether to request CUDA-backed embeddings.
        device_ids: Optional GPU IDs forwarded to ``fastembed``.
        batch_size: Default embedding batch size for indexers and server code.
    """

    threads: int | None = None
    cuda: bool = False
    device_ids: tuple[int, ...] | None = None
    batch_size: int = 64

    def text_embedding_kwargs(self, *, model_name: str) -> _TextEmbeddingKwargs:
        """Build keyword arguments for ``fastembed.TextEmbedding``.

        Args:
            model_name: Embedding model identifier to instantiate.

        Returns:
            Keyword arguments ready to unpack into ``fastembed.TextEmbedding``.
        """
        return cast(
            _TextEmbeddingKwargs,
            {
                "model_name": model_name,
                "threads": self.threads,
                "cuda": self.cuda,
                "device_ids": (list(self.device_ids) if self.device_ids is not None else None),
            },
        )


def load_embedding_runtime_config(*, default_batch_size: int = 64) -> EmbeddingRuntimeConfig:
    """Read shared embedding runtime settings from environment variables.

    Args:
        default_batch_size: Fallback batch size when ``EMBEDDING_BATCH_SIZE`` is unset or
            invalid.

    Returns:
        Runtime configuration reflecting the current environment.
    """
    return EmbeddingRuntimeConfig(
        threads=_parse_positive_int(os.environ.get("EMBEDDING_THREADS")),
        cuda=_parse_bool(os.environ.get("EMBEDDING_CUDA"), default=False),
        device_ids=_parse_csv_ints(os.environ.get("EMBEDDING_DEVICE_IDS")),
        batch_size=(
            _parse_positive_int(os.environ.get("EMBEDDING_BATCH_SIZE")) or default_batch_size
        ),
    )


__all__ = ["EmbeddingRuntimeConfig", "load_embedding_runtime_config"]
