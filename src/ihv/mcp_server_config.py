"""Environment-driven config helpers for the MCP server transport layer."""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import os

from ihv.retrieval_config import RetrievalConfig
from common.config.environment import (
    parse_bool as _parse_bool,
    parse_csv as _parse_csv,
    parse_float as _parse_float,
    parse_int as _parse_int,
)

AllowedNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


@dataclass(frozen=True)
class MCPAccessConfig:
    """Environment-driven access-control settings for the MCP server.

    Attributes:
        api_key: Optional shared API key required for authenticated requests.
        api_key_header: HTTP header name expected to carry the API key.
        allowed_networks: CIDR ranges allowed to access the server without rejection.
    """

    api_key: str | None
    api_key_header: str
    allowed_networks: tuple[AllowedNetwork, ...]


@dataclass(frozen=True)
class MCPTransportConfig:
    """Environment-driven transport settings for the MCP server.

    Attributes:
        host: Bind address for the HTTP transport.
        port: TCP port for the HTTP transport.
        sse_path: Canonical Server-Sent Events route exposed by the server.
    """

    host: str
    port: int
    sse_path: str


@dataclass(frozen=True)
class MCPServerConfig:
    """Environment-driven configuration for the MCP server transport layer.

    Attributes:
        qdrant_url: Base URL for the Qdrant instance serving search and fetch requests.
        qdrant_timeout_seconds: Request timeout applied to Qdrant client calls.
        embedding_model: Embedding model identifier used for query encoding.
        retrieval_config: Shared settings consumed by the direct search and fetch owners.
        search_top_k_default: Default result count used when callers omit `top_k`.
        access: Access-control settings loaded from MCP environment variables.
        transport: HTTP/SSE transport settings loaded from MCP environment variables.
    """

    qdrant_url: str
    qdrant_timeout_seconds: int
    embedding_model: str
    retrieval_config: RetrievalConfig
    search_top_k_default: int
    access: MCPAccessConfig
    transport: MCPTransportConfig


def load_access_config() -> MCPAccessConfig:
    """Load the MCP server's access-control settings from the environment.

    Returns:
        Parsed API-key and CIDR allow-list settings for request authorization.
    """
    return MCPAccessConfig(
        api_key=os.environ.get("MCP_API_KEY"),
        api_key_header=os.environ.get("MCP_API_KEY_HEADER", "x-api-key"),
        allowed_networks=tuple(
            ipaddress.ip_network(cidr, strict=False)
            for cidr in _parse_csv(os.environ.get("MCP_ALLOWED_CIDRS"))
        ),
    )


def load_transport_config() -> MCPTransportConfig:
    """Load the MCP server's transport settings from the environment.

    Returns:
        Parsed bind host, port, and SSE path settings for the HTTP transport.
    """
    return MCPTransportConfig(
        host=os.environ.get("MCP_HOST", "0.0.0.0"),
        port=_parse_int(os.environ.get("MCP_PORT"), default=9291),
        sse_path=os.environ.get("MCP_SSE_PATH", "/sse/"),
    )


def load_retrieval_config() -> RetrievalConfig:
    """Load the MCP server's shared retrieval config from the environment.

    Returns:
        Retrieval settings that control hybrid search, reranking, hierarchy,
        and path-prefix scoping for the MCP server.
    """
    return RetrievalConfig(
        collection=os.environ.get("QDRANT_COLLECTION", "ihv_chunks"),
        hybrid_enabled=_parse_bool(os.environ.get("HYBRID_RETRIEVAL"), default=True),
        bm25_refresh_seconds=_parse_int(
            os.environ.get("HYBRID_BM25_REFRESH_SECONDS"),
            default=300,
        ),
        keyword_weight=_parse_float(
            os.environ.get("HYBRID_KEYWORD_WEIGHT"),
            default=0.35,
        ),
        rerank_enabled=_parse_bool(os.environ.get("RERANKING"), default=False),
        rerank_top_n_default=_parse_int(os.environ.get("RERANK_TOP_N"), default=24),
        rerank_text_chars=_parse_int(os.environ.get("RERANK_TEXT_CHARS"), default=2000),
        hierarchical_enabled=_parse_bool(
            os.environ.get("HIERARCHICAL_CONTEXT"),
            default=True,
        ),
        hierarchical_use_child_filter=_parse_bool(
            os.environ.get("HIERARCHICAL_CHILD_FILTER"),
            default=True,
        ),
        allowed_path_prefixes=_parse_csv(os.environ.get("MCP_ALLOWED_PATH_PREFIXES")),
    )


def load_server_config() -> MCPServerConfig:
    """Load the MCP server's transport and retrieval config from the environment.

    Returns:
        Fully parsed server configuration for Qdrant connectivity, embeddings,
        access control, transport wiring, and retrieval defaults.
    """
    return MCPServerConfig(
        qdrant_url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
        qdrant_timeout_seconds=_parse_int(
            os.environ.get("QDRANT_TIMEOUT_SECONDS"),
            default=30,
            allow_float=True,
        ),
        embedding_model=os.environ.get(
            "EMBEDDING_MODEL",
            "BAAI/bge-base-en-v1.5",
        ),
        retrieval_config=load_retrieval_config(),
        search_top_k_default=_parse_int(os.environ.get("SEARCH_TOP_K"), default=8),
        access=load_access_config(),
        transport=load_transport_config(),
    )


__all__ = [
    "AllowedNetwork",
    "MCPAccessConfig",
    "MCPServerConfig",
    "MCPTransportConfig",
    "load_access_config",
    "load_retrieval_config",
    "load_server_config",
    "load_transport_config",
]
