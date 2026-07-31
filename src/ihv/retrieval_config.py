"""Define the shared configuration contract for direct retrieval owners."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalConfig:
    """Configure hybrid search and parent-aware fetch behavior.

    Attributes:
        collection: Qdrant collection used for search and fetch calls.
        hybrid_enabled: Enables BM25 refresh and dense-keyword score fusion.
        bm25_refresh_seconds: Minimum age, in seconds, before rebuilding the BM25 cache.
        keyword_weight: Relative weight applied to normalized BM25 scores during fusion.
        rerank_enabled: Enables the optional embedding-based reranking pass.
        rerank_top_n_default: Default candidate window size reranked when reranking is enabled.
        rerank_text_chars: Maximum text characters per candidate passed to reranking.
        hierarchical_enabled: Enables parent-child aware retrieval behavior.
        hierarchical_use_child_filter: Restricts initial search to child chunks when enabled.
        allowed_path_prefixes: Optional source-path prefixes allowed in returned results.
    """

    collection: str
    hybrid_enabled: bool = True
    bm25_refresh_seconds: int = 300
    keyword_weight: float = 0.35
    rerank_enabled: bool = False
    rerank_top_n_default: int = 24
    rerank_text_chars: int = 2000
    hierarchical_enabled: bool = True
    hierarchical_use_child_filter: bool = True
    allowed_path_prefixes: tuple[str, ...] = ()


__all__ = ["RetrievalConfig"]
