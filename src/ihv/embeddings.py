"""Embedding helpers built on top of `fastembed`.

These functions provide a small abstraction layer for producing dense vectors
from text inputs. The rest of the repo primarily uses `fastembed.TextEmbedding`
directly in hot paths (e.g., indexers) but these helpers are useful for scripts
and simple callers.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Sequence

from fastembed import TextEmbedding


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
        batch = texts[i:i + batch_size]
        yield embed_texts(batch, model_name=model_name)
