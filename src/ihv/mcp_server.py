"""MCP server for hybrid retrieval over Qdrant.

This module exposes a small MCP surface area:

- Tool `search(query)` returning candidate chunk IDs and titles.
- Tool `fetch(id)` returning the stored text and metadata for a chunk.

It also provides HTTP endpoints (`/search`, `/fetch`, `/health`) for simple
integration and debugging.

The retrieval pipeline itself lives in `ihv.retrieval_runtime`; this module is
responsible for environment/config parsing plus MCP and HTTP transport wiring.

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

from typing import Any

from fastmcp import FastMCP

from ihv.embeddings import create_text_embedder, load_embedding_runtime_config
from ihv.mcp_server_auth import AccessControlMiddleware, build_request_authorizer
from ihv.mcp_server_config import MCPServerConfig, load_server_config
from ihv.mcp_server_http import register_http_routes
from ihv.qdrant_helpers import build_qdrant_client
from ihv.retrieval_runtime import RetrievalRuntime
from ihv.result_formatting import build_mcp_fetch_response, build_mcp_search_response

_ALLOWED_MCP_TOOLS = {"search", "fetch"}


def build_server(*, config: MCPServerConfig | None = None) -> FastMCP:
    """Construct a configured `FastMCP` server instance.

    The returned server includes:
    - MCP tools: `search`, `fetch`
    - HTTP endpoints: `/health`, `/search`, `/fetch`, `/sse` redirect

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

    retrieval_runtime = RetrievalRuntime(
        qdrant=qdrant,
        embedder=embedder,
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

    def _search_results(query: str, top_k: int) -> list[dict[str, str]]:
        """Return lightweight results from the shared retrieval runtime."""
        return retrieval_runtime.search_results(query, top_k)

    def _fetch_result(chunk_id: str) -> dict[str, Any] | None:
        """Fetch one chunk payload from the shared retrieval runtime."""
        return retrieval_runtime.fetch_result(chunk_id)

    register_http_routes(
        mcp,
        request_authorizer=request_authorizer,
        search_results=_search_results,
        fetch_result=_fetch_result,
    )

    @mcp.tool()
    def search(query: str):
        """MCP tool: return search result IDs/titles for a query."""
        # OpenAI MCP docs expect a single query string argument.
        results = _search_results(query, server_config.search_top_k_default)
        return build_mcp_search_response(results)

    @mcp.tool()
    def fetch(id: str):
        """MCP tool: fetch the text/metadata for a chunk ID."""
        result = _fetch_result(id)
        return build_mcp_fetch_response(result, chunk_id=id)

    def _assert_allowed_tools(server: FastMCP) -> None:
        tools = getattr(server, "tools", None) or getattr(server, "_tools", None)
        if not tools:
            return
        names: set[str] = set()
        for tool in tools:
            name = getattr(tool, "name", None)
            if not name and isinstance(tool, dict):
                name = tool.get("name")
            if not name:
                continue
            names.add(str(name))
        unexpected = names - _ALLOWED_MCP_TOOLS
        if unexpected:
            raise RuntimeError(f"Unexpected MCP tools registered: {sorted(unexpected)}")

    _assert_allowed_tools(mcp)

    return mcp


def main() -> None:
    """CLI entrypoint to run the MCP server."""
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
