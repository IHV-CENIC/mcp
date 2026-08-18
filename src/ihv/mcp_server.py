"""MCP server for hybrid retrieval over Qdrant.

This module exposes a small MCP surface area:

- Tool `search(query)` returning candidate chunk IDs and titles.
- Tool `fetch(id)` returning the stored text and metadata for a chunk.

It also provides HTTP endpoints (`/search`, `/fetch`, `/health`) for simple
integration and debugging.

Cached hybrid search and parent-aware fetch have direct owners; this module composes them with
environment/config parsing plus MCP and HTTP transport wiring.

Environment variables:
    Qdrant:
        - `QDRANT_URL` (default: http://localhost:6333)
        - `QDRANT_API_KEY` (optional)
        - `QDRANT_COLLECTION` (default: ihv_chunks)
        - `QDRANT_TIMEOUT_SECONDS` (default: 30)
    Embedding:
        - `EMBEDDING_MODEL` (default: BAAI/bge-base-en-v1.5)
        - `EMBEDDING_THREADS` (optional)
        - `EMBEDDING_CUDA` (optional)
        - `EMBEDDING_DEVICE_IDS` (optional)
        - `FASTEMBED_CACHE_PATH` (optional)
    Hybrid retrieval:
        - `HYBRID_RETRIEVAL` (default: 1)
        - `HYBRID_BM25_REFRESH_SECONDS` (default: 300)
        - `HYBRID_KEYWORD_WEIGHT` (default: 0.35)
    Reranking:
        - `RERANKING` (default: 0)
        - `RERANK_TOP_N` (default: 24)
        - `RERANK_TEXT_CHARS` (default: 2000)
    Result sizing:
        - `SEARCH_TOP_K` (default: 8)
    Hierarchical behavior:
        - `HIERARCHICAL_CONTEXT` (default: 1)
        - `HIERARCHICAL_CHILD_FILTER` (default: 1)
    MCP server:
        - `MCP_HOST` (default: 0.0.0.0)
        - `MCP_PORT` (default: 9291)
        - `MCP_SSE_PATH` (default: /sse/)
    Access control:
        - `MCP_API_KEY` (optional, require API key)
        - `MCP_API_KEY_HEADER` (default: x-api-key)
        - `MCP_ALLOWED_CIDRS` (optional, comma-separated CIDR allowlist)
        - `MCP_ALLOWED_PATH_PREFIXES` (optional, comma-separated path prefixes)
"""

from __future__ import annotations

import asyncio
from functools import partial

from fastmcp import FastMCP

from ihv.embedding_config import load_embedding_runtime_config
from ihv.embeddings import create_text_embedder
from ihv.mcp_server_auth import AccessControlMiddleware, build_request_authorizer
from ihv.mcp_server_config import MCPServerConfig, load_server_config
from ihv.mcp_server_http import register_http_routes
from ihv.qdrant_transport import build_qdrant_client
from ihv.retrieval_fetch import fetch_retrieval_result
from ihv.retrieval_search import HybridSearch
from ihv.result_formatting import (
    build_mcp_fetch_response,
    build_mcp_search_response,
)

_ALLOWED_MCP_TOOLS = {"search", "fetch"}


async def _assert_allowed_tools(server: FastMCP) -> None:
    """Raise when a FastMCP server exposes a tool outside the IHV contract.

    Args:
        server: Configured FastMCP server whose public tool registry is inspected.

    Raises:
        RuntimeError: If the registered tool names contain an unsupported entry.
    """

    # This is construction-time registry validation, not an MCP request. FastMCP 3.4 runs
    # request middleware for ``list_tools`` by default, which would incorrectly ask the HTTP
    # access-control layer to authorize a request that does not exist yet.
    unexpected = {
        tool.name for tool in await server.list_tools(run_middleware=False)
    } - _ALLOWED_MCP_TOOLS
    if unexpected:
        raise RuntimeError(f"Unexpected MCP tools registered: {sorted(unexpected)}")


def build_server(*, config: MCPServerConfig | None = None) -> FastMCP:
    """Construct a configured `FastMCP` server instance.

    The returned server includes:
    - MCP tools: `search`, `fetch`
    - HTTP endpoints: `/health`, `/search`, `/fetch`, `/sse` redirect

    Args:
        config: Optional preloaded MCP server configuration. When omitted, the
            environment-driven config loaders are used.

    Returns:
        A configured `FastMCP` instance.
    """
    server_config = config or load_server_config()
    embedding_config = load_embedding_runtime_config()

    embedder = create_text_embedder(
        model_name=server_config.embedding_model,
        runtime_config=embedding_config,
        retry_invalid_protobuf=True,
    )
    qdrant = build_qdrant_client(
        qdrant_url=server_config.qdrant_url,
        timeout=server_config.qdrant_timeout_seconds,
    )

    hybrid_search = HybridSearch(
        qdrant=qdrant,
        embedder=embedder,
        config=server_config.retrieval_config,
    )
    fetch_result = partial(
        fetch_retrieval_result,
        qdrant,
        config=server_config.retrieval_config,
    )

    request_authorizer = build_request_authorizer(server_config.access)

    mcp = FastMCP(
        "ihv-rag",
        instructions=(
            "Tools: search(query) -> JSON {results:[{id,title,url}]}; "
            "fetch(id) -> JSON {id,title,text,url,metadata}."
        ),
        middleware=[AccessControlMiddleware(request_authorizer)],
    )

    register_http_routes(
        mcp,
        request_authorizer=request_authorizer,
        search_results=hybrid_search.search_results,
        fetch_result=fetch_result,
    )

    @mcp.tool()
    def search(query: str):
        """Return lightweight retrieval matches for a query.

        Args:
            query: Raw retrieval query string supplied by the MCP caller.

        Returns:
            MCP text-content payload wrapping the shared search response envelope.
        """
        # OpenAI MCP docs expect a single query string argument.
        results = hybrid_search.search_results(query, server_config.search_top_k_default)
        return build_mcp_search_response(results)

    @mcp.tool()
    def fetch(id: str):
        """Fetch the text and metadata for one retrieval chunk.

        Args:
            id: Retrieval chunk identifier supplied by the MCP caller.

        Returns:
            MCP text-content payload wrapping the shared fetch response shape.
        """
        result = fetch_result(id)
        return build_mcp_fetch_response(result, chunk_id=id)

    asyncio.run(_assert_allowed_tools(mcp))

    return mcp


def main() -> None:
    """CLI entrypoint to run the MCP server.

    Loads environment-driven config, builds the FastMCP server, and starts the
    SSE transport on the configured host, port, and path.
    """
    config = load_server_config()
    mcp = build_server(config=config)
    mcp.run(
        transport="sse",
        host=config.transport.host,
        port=config.transport.port,
        path=config.transport.sse_path,
    )


if __name__ == "__main__":
    main()
