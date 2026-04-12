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

from dataclasses import dataclass
import ipaddress
import json
import os
from typing import Any, cast

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_request
from fastmcp.server.middleware import Middleware, MiddlewareContext
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response

from ihv.embeddings import create_text_embedder, load_embedding_runtime_config
from ihv.env_helpers import parse_bool
from ihv.qdrant_helpers import build_qdrant_client
from ihv.retrieval_runtime import RetrievalRuntime, RetrievalRuntimeConfig

_ALLOWED_MCP_TOOLS = {"search", "fetch"}
_HTTP_SEARCH_TOP_K_DEFAULT = 8

AllowedNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


@dataclass(frozen=True)
class MCPServerConfig:
    """Environment-driven configuration for the MCP server transport layer."""

    qdrant_url: str
    qdrant_timeout_seconds: int
    embedding_model: str
    retrieval_config: RetrievalRuntimeConfig
    search_top_k_default: int
    mcp_api_key: str | None
    mcp_api_key_header: str
    allowed_networks: tuple[AllowedNetwork, ...]
    host: str
    port: int
    sse_path: str


def _env_bool(name: str, *, default: bool) -> bool:
    """Parse a boolean environment variable while preserving legacy defaults."""
    return parse_bool(os.environ.get(name), default=default)


def _env_int(name: str, *, default: int, allow_float: bool = False) -> int:
    """Parse an integer environment variable, optionally tolerating float strings."""
    raw = os.environ.get(name, str(default))
    return int(float(raw)) if allow_float else int(raw)


def _env_float(name: str, *, default: float) -> float:
    """Parse a float environment variable."""
    return float(os.environ.get(name, str(default)))


def _env_csv(name: str) -> tuple[str, ...]:
    """Parse a comma-separated environment variable into stripped items."""
    return tuple(item.strip() for item in os.environ.get(name, "").split(",") if item.strip())


def _load_server_config() -> MCPServerConfig:
    """Load the MCP server's transport and retrieval config from the environment."""
    allowed_networks = tuple(
        ipaddress.ip_network(cidr, strict=False) for cidr in _env_csv("MCP_ALLOWED_CIDRS")
    )
    return MCPServerConfig(
        qdrant_url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
        qdrant_timeout_seconds=_env_int(
            "QDRANT_TIMEOUT_SECONDS",
            default=30,
            allow_float=True,
        ),
        embedding_model=os.environ.get(
            "EMBEDDING_MODEL",
            "BAAI/bge-base-en-v1.5",
        ),
        retrieval_config=RetrievalRuntimeConfig(
            collection=os.environ.get("QDRANT_COLLECTION", "ihv_chunks"),
            hybrid_enabled=_env_bool("HYBRID_RETRIEVAL", default=True),
            bm25_refresh_seconds=_env_int(
                "HYBRID_BM25_REFRESH_SECONDS",
                default=300,
            ),
            keyword_weight=_env_float("HYBRID_KEYWORD_WEIGHT", default=0.35),
            rerank_enabled=_env_bool("RERANKING", default=False),
            rerank_top_n_default=_env_int("RERANK_TOP_N", default=24),
            rerank_text_chars=_env_int("RERANK_TEXT_CHARS", default=2000),
            hierarchical_enabled=_env_bool("HIERARCHICAL_CONTEXT", default=True),
            hierarchical_use_child_filter=_env_bool(
                "HIERARCHICAL_CHILD_FILTER",
                default=True,
            ),
            allowed_path_prefixes=_env_csv("MCP_ALLOWED_PATH_PREFIXES"),
        ),
        search_top_k_default=_env_int("SEARCH_TOP_K", default=8),
        mcp_api_key=os.environ.get("MCP_API_KEY"),
        mcp_api_key_header=os.environ.get("MCP_API_KEY_HEADER", "x-api-key"),
        allowed_networks=allowed_networks,
        host=os.environ.get("MCP_HOST", "0.0.0.0"),
        port=_env_int("MCP_PORT", default=9291),
        sse_path=os.environ.get("MCP_SSE_PATH", "/sse/"),
    )


async def _load_request_json(request: Request) -> dict[str, object]:
    """Best-effort JSON body loader for HTTP wrappers."""
    try:
        body = await request.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


def _coerce_top_k(top_k_raw: object, *, default: int = _HTTP_SEARCH_TOP_K_DEFAULT) -> int:
    """Parse the HTTP `top_k` parameter using the route's existing fallback."""
    try:
        if top_k_raw is None:
            return default
        top_k_text = f"{top_k_raw}"
        return int(top_k_text)
    except Exception:
        return default


async def _parse_http_search_request(request: Request) -> tuple[str, int]:
    """Extract the search query and `top_k` from a GET or POST request."""
    top_k_raw: object
    if request.method == "GET":
        query = str(request.query_params.get("q") or request.query_params.get("query") or "")
        top_k_raw = cast(object, request.query_params.get("top_k"))
    else:
        body = await _load_request_json(request)
        query = str(body.get("q") or body.get("query") or body.get("text") or "")
        top_k_raw = body.get("top_k")
    return query, _coerce_top_k(top_k_raw)


async def _parse_http_fetch_request(request: Request) -> str:
    """Extract the requested chunk ID from a GET or POST request."""
    if request.method == "GET":
        return str(request.query_params.get("id") or "")
    body = await _load_request_json(request)
    return str(body.get("id") or "")


def build_server(*, config: MCPServerConfig | None = None) -> FastMCP:
    """Construct a configured `FastMCP` server instance.

    The returned server includes:
    - MCP tools: `search`, `fetch`
    - HTTP endpoints: `/health`, `/search`, `/fetch`, `/sse` redirect

    Returns:
        A configured `FastMCP` instance.
    """
    server_config = config or _load_server_config()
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

    def _extract_api_key(request: Request) -> str | None:
        header_key = server_config.mcp_api_key_header.strip()
        key = request.headers.get(header_key)
        if not key:
            auth = request.headers.get("authorization")
            if auth and auth.lower().startswith("bearer "):
                key = auth[7:].strip()
        if not key:
            key = request.query_params.get("api_key")
        return key

    def _is_request_allowed(request: Request) -> bool:
        if server_config.allowed_networks:
            client_host = request.client.host if request.client else ""
            if not client_host:
                return False
            try:
                client_ip = ipaddress.ip_address(client_host)
            except ValueError:
                return False
            if not any(client_ip in net for net in server_config.allowed_networks):
                return False
        if server_config.mcp_api_key:
            key = _extract_api_key(request)
            if key != server_config.mcp_api_key:
                return False
        return True

    def _require_http_auth(request: Request) -> Response | None:
        if not server_config.mcp_api_key and not server_config.allowed_networks:
            return None
        if _is_request_allowed(request):
            return None
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    class AccessControlMiddleware(Middleware):
        async def on_request(
            self,
            context: MiddlewareContext[Any],
            call_next: Any,
        ) -> Any:
            if not server_config.mcp_api_key and not server_config.allowed_networks:
                return await call_next(context)
            try:
                request = get_http_request()
            except Exception as exc:
                raise ToolError("Unauthorized") from exc
            if not _is_request_allowed(request):
                raise ToolError("Unauthorized")
            return await call_next(context)

    mcp = FastMCP(
        "ihv-rag",
        instructions=(
            "Tools: search(query) -> JSON {results:[{id,title,url}]}; "
            "fetch(id) -> JSON {id,title,text,url,metadata}."
        ),
        middleware=[AccessControlMiddleware()],
    )

    def _search_results(query: str, top_k: int) -> list[dict[str, str]]:
        """Return lightweight results from the shared retrieval runtime."""
        return retrieval_runtime.search_results(query, top_k)

    def _fetch_result(chunk_id: str) -> dict[str, Any] | None:
        """Fetch one chunk payload from the shared retrieval runtime."""
        return retrieval_runtime.fetch_result(chunk_id)

    @mcp.custom_route("/health", methods=["GET"], include_in_schema=False)
    async def health(request: Request) -> Response:
        """Health check endpoint."""
        auth_error = _require_http_auth(request)
        if auth_error:
            return auth_error
        return JSONResponse({"status": "ok"})

    @mcp.custom_route("/sse", methods=["GET"], include_in_schema=False)
    async def sse_no_slash_redirect(request: Request) -> Response:
        """Redirect `/sse` to the canonical `/sse/` path."""
        auth_error = _require_http_auth(request)
        if auth_error:
            return auth_error
        return RedirectResponse(url="/sse/", status_code=307)

    @mcp.custom_route("/search", methods=["GET", "POST"], include_in_schema=False)
    async def http_search(request: Request) -> Response:
        """HTTP wrapper for search.

        Accepts:
            - GET: `?q=` or `?query=`, optional `?top_k=`
            - POST JSON: `{q|query|text: str, top_k?: int}`
        """
        auth_error = _require_http_auth(request)
        if auth_error:
            return auth_error
        query, top_k = await _parse_http_search_request(request)

        return JSONResponse({"results": _search_results(query, top_k)})

    @mcp.custom_route("/fetch", methods=["GET", "POST"], include_in_schema=False)
    async def http_fetch(request: Request) -> Response:
        """HTTP wrapper for fetch.

        Accepts:
            - GET: `?id=`
            - POST JSON: `{id: str}`
        """
        auth_error = _require_http_auth(request)
        if auth_error:
            return auth_error
        chunk_id = await _parse_http_fetch_request(request)

        result = _fetch_result(chunk_id)
        if result is None:
            return JSONResponse(
                {"error": "not_found", "id": (chunk_id or "").strip()},
                status_code=200,
            )
        return JSONResponse(result)

    @mcp.tool()
    def search(query: str):
        """MCP tool: return search result IDs/titles for a query."""
        # OpenAI MCP docs expect a single query string argument.
        results = _search_results(query, server_config.search_top_k_default)
        return [{"type": "text", "text": json.dumps({"results": results})}]

    @mcp.tool()
    def fetch(id: str):
        """MCP tool: fetch the text/metadata for a chunk ID."""
        result = _fetch_result(id)
        if result is None:
            missing = {
                "id": (id or "").strip(),
                "title": "",
                "text": "",
                "url": "",
                "metadata": {"error": "not_found"},
            }
            return [
                {
                    "type": "text",
                    "text": json.dumps(missing, ensure_ascii=False),
                }
            ]

        # OpenAI MCP docs expect a JSON-encoded object with these keys.
        metadata = dict(result.get("metadata") or {})
        metadata.setdefault("untrusted", True)
        metadata.setdefault("source", "qdrant")
        metadata.setdefault("tool", "fetch")
        doc = {
            "id": result.get("id", ""),
            "title": result.get("title", ""),
            "text": result.get("text", ""),
            "url": result.get("url", ""),
            "metadata": metadata,
        }
        return [{"type": "text", "text": json.dumps(doc, ensure_ascii=False)}]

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
    config = _load_server_config()
    mcp = build_server(config=config)
    mcp.run(
        transport="sse",
        host=config.host,
        port=config.port,
        path=config.sse_path,
    )


if __name__ == "__main__":
    main()
