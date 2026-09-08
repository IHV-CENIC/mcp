"""Lightweight BM25 keyword search utilities.

This module implements a small, dependency-free Okapi BM25 index intended for
hybrid retrieval (dense vectors + keyword search) in the MCP server.

Design goals:
- Keep indexing and scoring in-memory and fast for small/medium corpora.
- Avoid external search services for simple keyword fallback.
- Leave score normalization and fusion to the retrieval ranking module.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms.

    This is intentionally simple (regex-based) and geared toward keyword match
    rather than linguistic correctness.

    Args:
        text: Input text.

    Returns:
        A list of tokens (possibly empty).
    """
    return _TOKEN_RE.findall((text or "").lower())


@dataclass(frozen=True)
class BM25Doc:
    """A document record suitable for BM25 indexing.

    Attributes:
        id: Stable identifier for the document (often a Qdrant point ID).
        title: Human-readable title for UI/display.
        url: A retrievable reference (often a file path).
        text: The body text used for tokenization and scoring.
    """

    id: str
    title: str
    url: str
    text: str


class BM25Index:
    """An in-memory Okapi BM25 index.

    The index stores postings lists per token, document lengths, and token IDF.
    It is optimized for repeated queries against a fixed corpus.
    """

    def __init__(
        self,
        docs: list[BM25Doc],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """Build an index from a list of documents.

        Args:
            docs: Documents to index.
            k1: BM25 term-frequency saturation parameter.
            b: BM25 length normalization parameter.
        """
        self._docs = docs
        self._k1 = float(k1)
        self._b = float(b)

        tokenized: list[list[str]] = [_tokenize(d.text) for d in docs]
        self._doc_len = [len(toks) for toks in tokenized]
        self._avgdl = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 0.0

        # postings[token] -> list of (doc_idx, tf)
        postings: dict[str, list[tuple[int, int]]] = {}

        for doc_idx, toks in enumerate(tokenized):
            counts = Counter(toks)
            for token, tf in counts.items():
                postings.setdefault(token, []).append((doc_idx, tf))

        self._postings = postings
        self._idf = _compute_idf(postings, n_docs=len(docs))

    @property
    def docs(self) -> list[BM25Doc]:
        """Return the indexed documents in their original order."""
        return self._docs

    def search(self, query: str, *, limit: int = 20) -> list[tuple[BM25Doc, float]]:
        """Search the corpus using BM25 scoring.

        Args:
            query: Free-text query.
            limit: Maximum number of scored documents to return.

        Returns:
            A list of (document, score) sorted by decreasing score.
        """
        if not self._docs:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = [0.0] * len(self._docs)
        avgdl = self._avgdl or 1.0
        k1 = self._k1
        b = self._b

        for token in query_tokens:
            idf = self._idf.get(token)
            if idf is None:
                continue
            postings = self._postings.get(token)
            if not postings:
                continue
            for doc_idx, tf in postings:
                dl = self._doc_len[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                scores[doc_idx] += idf * ((tf * (k1 + 1.0)) / (denom or 1.0))

        scored = [(self._docs[i], s) for i, s in enumerate(scores) if s > 0.0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[: max(1, int(limit))]


def _compute_idf(
    postings: dict[str, list[tuple[int, int]]], *, n_docs: int
) -> dict[str, float]:
    """Compute per-token IDF values using Okapi BM25's IDF formula.

    Args:
        postings: One entry per document containing each token.
        n_docs: Total number of documents in the corpus.

    Returns:
        Mapping token -> IDF.
    """
    # Okapi BM25 IDF
    # idf = ln(1 + (N - df + 0.5)/(df + 0.5))
    idf: dict[str, float] = {}
    n = max(1, int(n_docs))
    for token, entries in postings.items():
        freq = len(entries)
        idf[token] = math.log(1.0 + ((n - freq + 0.5) / (freq + 0.5)))
    return idf


__all__ = ["BM25Doc", "BM25Index"]
