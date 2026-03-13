"""MCP server for hybrid (vector + keyword) retrieval over Qdrant.

This module exposes a small MCP surface area:

- Tool `search(query)` returning candidate chunk IDs and titles.
- Tool `fetch(id)` returning the stored text and metadata for a chunk.

It also provides HTTP endpoints (`/search`, `/fetch`, `/health`) for simple
integration and debugging.

Retrieval modes:
    - Dense vector search (always on).
    - Optional BM25 keyword search (hybrid fusion).
    - Optional reranking (re-embed candidates and re-score by cosine similarity).
    - Optional hierarchical context (dedupe by parent chunk and fetch parent
      payloads for child results).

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

import ipaddress
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from fastembed import TextEmbedding
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_request
from fastmcp.server.middleware import Middleware, MiddlewareContext
from qdrant_client import QdrantClient
from qdrant_client.http.models import FieldCondition, Filter, MatchValue
from qdrant_client.http.exceptions import ResponseHandlingException
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response

from ihv.bm25 import BM25Doc, BM25Index, minmax_normalize

_ALLOWED_MCP_TOOLS = {"search", "fetch"}


def build_server() -> FastMCP:
    """Construct a configured `FastMCP` server instance.

    The returned server includes:
    - MCP tools: `search`, `fetch`
    - HTTP endpoints: `/health`, `/search`, `/fetch`, `/sse` redirect

    Returns:
        A configured `FastMCP` instance.
    """
    qdrant_url = os.environ.get("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key = os.environ.get("QDRANT_API_KEY")
    collection = os.environ.get("QDRANT_COLLECTION", "ihv_chunks")
    qdrant_timeout_seconds = int(float(os.environ.get("QDRANT_TIMEOUT_SECONDS", "30")))
    embedding_model = os.environ.get(
        "EMBEDDING_MODEL",
        "BAAI/bge-base-en-v1.5",
    )

    embedding_threads_env = os.environ.get("EMBEDDING_THREADS", "")
    embedding_threads = (
        int(embedding_threads_env)
        if embedding_threads_env.strip().isdigit() and int(embedding_threads_env) > 0
        else None
    )

    embedding_cuda = os.environ.get("EMBEDDING_CUDA", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    embedding_device_ids_env = os.environ.get("EMBEDDING_DEVICE_IDS", "")
    embedding_device_ids = [
        int(x) for x in embedding_device_ids_env.split(",") if x.strip().isdigit()
    ] or None

    hybrid_enabled = os.environ.get("HYBRID_RETRIEVAL", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    bm25_refresh_seconds = int(os.environ.get("HYBRID_BM25_REFRESH_SECONDS", "300"))
    keyword_weight = float(os.environ.get("HYBRID_KEYWORD_WEIGHT", "0.35"))

    rerank_enabled = os.environ.get("RERANKING", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    rerank_top_n_default = int(os.environ.get("RERANK_TOP_N", "24"))
    rerank_text_chars = int(os.environ.get("RERANK_TEXT_CHARS", "2000"))

    search_top_k_default = int(os.environ.get("SEARCH_TOP_K", "8"))

    hierarchical_enabled = os.environ.get("HIERARCHICAL_CONTEXT", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    hierarchical_use_child_filter = os.environ.get(
        "HIERARCHICAL_CHILD_FILTER", "1"
    ).strip().lower() not in {"0", "false", "no", "off"}

    mcp_api_key = os.environ.get("MCP_API_KEY")
    mcp_api_key_header = os.environ.get("MCP_API_KEY_HEADER", "x-api-key")
    allowed_cidrs_env = os.environ.get("MCP_ALLOWED_CIDRS", "")
    allowed_networks = [
        ipaddress.ip_network(cidr.strip(), strict=False)
        for cidr in allowed_cidrs_env.split(",")
        if cidr.strip()
    ]
    allowed_path_prefixes = [
        prefix.strip()
        for prefix in os.environ.get("MCP_ALLOWED_PATH_PREFIXES", "").split(",")
        if prefix.strip()
    ]

    def _purge_fastembed_optimized_model() -> None:
        """Remove cached optimized ONNX model artifacts.

        This is a targeted workaround for a known `fastembed` failure mode where
        a previously cached optimized model becomes incompatible and triggers an
        INVALID_PROTOBUF/InvalidProtobuf error.
        """
        cache_root = Path(os.environ.get("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache"))
        if not cache_root.exists():
            return
        for optimized in cache_root.rglob("model_optimized.onnx"):
            try:
                optimized.unlink()
            except FileNotFoundError:
                pass

    try:
        embedder = TextEmbedding(
            model_name=embedding_model,
            threads=embedding_threads,
            cuda=embedding_cuda,
            device_ids=embedding_device_ids,
        )
    except Exception as e:
        msg = str(e)
        if "INVALID_PROTOBUF" not in msg and "InvalidProtobuf" not in msg:
            raise
        _purge_fastembed_optimized_model()
        embedder = TextEmbedding(
            model_name=embedding_model,
            threads=embedding_threads,
            cuda=embedding_cuda,
            device_ids=embedding_device_ids,
        )
    qdrant = QdrantClient(
        url=qdrant_url,
        api_key=qdrant_api_key,
        timeout=qdrant_timeout_seconds,
    )

    bm25_index: BM25Index | None = None
    bm25_built_at: float = 0.0

    def _maybe_build_bm25_index() -> BM25Index | None:
        """Build (or reuse) a BM25 index over Qdrant payload text.

        The BM25 index is rebuilt on a timer (`HYBRID_BM25_REFRESH_SECONDS`).
        When hierarchical filtering is enabled, the index can be restricted to
        child chunks to reduce duplication.

        Returns:
            A `BM25Index` instance, or `None` if hybrid retrieval is disabled.
        """
        nonlocal bm25_index, bm25_built_at
        if not hybrid_enabled:
            return None

        now = time.time()
        if bm25_index is not None and (now - bm25_built_at) < max(5, bm25_refresh_seconds):
            return bm25_index

        docs: list[BM25Doc] = []
        try:
            offset: Any = None
            scroll_filter: Filter | None = None
            if hierarchical_enabled and hierarchical_use_child_filter:
                scroll_filter = Filter(
                    must=[
                        FieldCondition(
                            key="chunk_level",
                            match=MatchValue(value="child"),
                        )
                    ]
                )

            while True:
                points, next_offset = qdrant.scroll(
                    collection_name=collection,
                    limit=256,
                    with_payload=["text", "title", "source_path"],
                    with_vectors=False,
                    scroll_filter=scroll_filter,
                    offset=offset,
                )
                for p in points:
                    payload = p.payload or {}
                    text = payload.get("text") or ""
                    if not text:
                        continue
                    title = payload.get("title") or payload.get("source_path") or ""
                    url = payload.get("source_path") or ""
                    docs.append(
                        BM25Doc(
                            id=str(p.id),
                            title=str(title),
                            url=str(url),
                            text=str(text),
                        )
                    )

                if next_offset is None:
                    break
                offset = next_offset
        except Exception:
            return bm25_index

        bm25_index = BM25Index(docs)
        bm25_built_at = now
        return bm25_index

    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        dot = 0.0
        na = 0.0
        nb = 0.0
        for x, y in zip(a, b, strict=False):
            dot += x * y
            na += x * x
            nb += y * y
        denom = math.sqrt(na) * math.sqrt(nb)
        if denom <= 0.0:
            return 0.0
        return dot / denom

    def _extract_api_key(request: Request) -> str | None:
        header_key = mcp_api_key_header.strip()
        key = request.headers.get(header_key)
        if not key:
            auth = request.headers.get("authorization")
            if auth and auth.lower().startswith("bearer "):
                key = auth[7:].strip()
        if not key:
            key = request.query_params.get("api_key")
        return key

    def _is_request_allowed(request: Request) -> bool:
        if allowed_networks:
            client_host = request.client.host if request.client else ""
            if not client_host:
                return False
            try:
                client_ip = ipaddress.ip_address(client_host)
            except ValueError:
                return False
            if not any(client_ip in net for net in allowed_networks):
                return False
        if mcp_api_key:
            key = _extract_api_key(request)
            if key != mcp_api_key:
                return False
        return True

    def _path_allowed(source_path: str) -> bool:
        if not allowed_path_prefixes:
            return True
        return any(source_path.startswith(prefix) for prefix in allowed_path_prefixes)

    def _require_http_auth(request: Request) -> Response | None:
        if not mcp_api_key and not allowed_networks:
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
            if not mcp_api_key and not allowed_networks:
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
        """Run the configured retrieval pipeline and return lightweight results.

        Args:
            query: Free-text query.
            top_k: Maximum number of results to return (bounded internally).

        Returns:
            A list of dicts with keys: `id`, `title`, `url`.
        """
        query_text = (query or "").strip()
        if not query_text:
            return []

        limit = max(1, min(int(top_k), 50))

        query_vector = next(iter(embedder.embed([query_text]))).tolist()
        vec_filter: Filter | None = None
        if hierarchical_enabled and hierarchical_use_child_filter:
            vec_filter = Filter(
                must=[
                    FieldCondition(
                        key="chunk_level",
                        match=MatchValue(value="child"),
                    )
                ]
            )

        vec_response = None
        try:
            vec_response = qdrant.query_points(
                collection_name=collection,
                query=query_vector,
                query_filter=vec_filter,
                limit=limit,
                with_payload=True,
            )
        except Exception as e:
            # If the filtered query times out, fall back to an unfiltered query.
            if isinstance(e, ResponseHandlingException) and "timed out" in str(e).lower():
                vec_response = None
            try:
                vec_response = qdrant.query_points(
                    collection_name=collection,
                    query=query_vector,
                    limit=limit,
                    with_payload=True,
                )
            except Exception:
                return []

        candidates: dict[str, dict[str, Any]] = {}
        vec_scores: list[float] = []
        vec_ids: list[str] = []
        for hit in vec_response.points if vec_response else []:
            payload = hit.payload or {}
            source_path = str(payload.get("source_path") or "")
            if not _path_allowed(source_path):
                continue
            title = payload.get("title") or source_path or ""
            url = source_path
            text = payload.get("text") or ""
            chunk_id = str(hit.id)
            score = float(getattr(hit, "score", 0.0) or 0.0)
            parent_id = payload.get("parent_chunk_id") or None
            candidates[chunk_id] = {
                "id": chunk_id,
                "title": str(title),
                "url": str(url),
                "text": str(text),
                "vec_score": score,
                "kw_score": 0.0,
                "parent_id": str(parent_id) if parent_id else None,
            }
            vec_ids.append(chunk_id)
            vec_scores.append(score)

        kw_index = _maybe_build_bm25_index()
        kw_scores: list[float] = []
        kw_ids: list[str] = []
        if kw_index is not None:
            for doc, score in kw_index.search(query_text, limit=limit * 3):
                if not _path_allowed(str(doc.url or "")):
                    continue
                chunk_id = doc.id
                existing = candidates.get(chunk_id)
                if existing is None:
                    candidates[chunk_id] = {
                        "id": chunk_id,
                        "title": doc.title,
                        "url": doc.url,
                        "text": doc.text,
                        "vec_score": 0.0,
                        "kw_score": float(score),
                    }
                else:
                    existing["kw_score"] = float(score)
                kw_ids.append(chunk_id)
                kw_scores.append(float(score))

        vec_norm_by_id = dict(zip(vec_ids, minmax_normalize(vec_scores), strict=False))
        kw_norm_by_id = dict(zip(kw_ids, minmax_normalize(kw_scores), strict=False))

        combined: list[tuple[float, dict[str, Any]]] = []
        for chunk_id, item in candidates.items():
            vec_n = float(vec_norm_by_id.get(chunk_id, 0.0))
            kw_n = float(kw_norm_by_id.get(chunk_id, 0.0))
            combined_score = (1.0 - keyword_weight) * vec_n + keyword_weight * kw_n
            combined.append((combined_score, item))

        combined.sort(key=lambda x: x[0], reverse=True)

        if hierarchical_enabled and combined:
            best_score_by_parent: dict[str, float] = {}
            best_item_by_parent: dict[str, dict[str, Any]] = {}

            for combined_score, item in combined:
                parent_key = str(item.get("parent_id") or item.get("id"))
                prev_score = best_score_by_parent.get(parent_key, -1.0)
                if combined_score > prev_score:
                    best_score_by_parent[parent_key] = float(combined_score)
                    best_item_by_parent[parent_key] = item

            # Dedupe by parent, but return the *child* ID. This guarantees the
            # returned ID exists even if parent chunks weren't indexed.
            combined = [
                (best_score_by_parent[parent_id], best_item_by_parent[parent_id])
                for parent_id in best_item_by_parent.keys()
            ]
            combined.sort(key=lambda x: x[0], reverse=True)

        if rerank_enabled and combined:
            rerank_n = max(limit, limit * 3, rerank_top_n_default)
            top = combined[:rerank_n]

            texts: list[str] = []
            for _, item in top:
                t = str(item.get("text") or "")
                texts.append(t[: max(0, rerank_text_chars)])

            try:
                doc_vecs = [v.tolist() for v in embedder.embed(texts)]
                sims = [_cosine_similarity(query_vector, dv) for dv in doc_vecs]
                sim_norm = minmax_normalize(sims)
                reranked = list(zip(sim_norm, top, strict=True))
                reranked.sort(key=lambda x: x[0], reverse=True)
                combined = [x[1] for x in reranked] + combined[rerank_n:]
            except Exception:
                pass

        results = [
            {"id": c[1]["id"], "title": c[1]["title"], "url": c[1]["url"]}
            for c in combined[:limit]
        ]
        return results

    def _fetch_result(chunk_id: str) -> dict[str, Any] | None:
        """Fetch the full payload for a chunk ID.

        When hierarchical context is enabled and the requested chunk is a child
        with a parent, this function prefers returning the parent's payload.

        Args:
            chunk_id: Qdrant point ID.

        Returns:
            A JSON-serializable dict with `id`, `title`, `url`, `metadata`, and
            `text`, or `None` if not found.
        """
        cid = (chunk_id or "").strip()
        if not cid:
            return None

        try:
            points = qdrant.retrieve(
                collection_name=collection,
                ids=[cid],
                with_payload=True,
            )
        except Exception:
            return None

        if not points:
            return None

        payload = points[0].payload or {}
        parent_id = payload.get("parent_chunk_id")
        chunk_level = payload.get("chunk_level")

        if hierarchical_enabled and chunk_level == "child" and parent_id:
            try:
                parent_points = qdrant.retrieve(
                    collection_name=collection,
                    ids=[str(parent_id)],
                    with_payload=True,
                )
            except Exception:
                parent_points = []
            if parent_points and parent_points[0].payload:
                payload = parent_points[0].payload or {}
                cid = str(parent_points[0].id)

        source_path = str(payload.get("source_path", ""))
        if not _path_allowed(source_path):
            return None
        title = payload.get("title") or source_path or cid
        url = payload.get("url") or source_path or ""
        page_start = payload.get("page_start", "")
        page_end = payload.get("page_end", "")
        return {
            "id": cid,
            "title": title,
            "url": url,
            "metadata": {
                "source_path": source_path,
                "page_start": page_start,
                "page_end": page_end,
            },
            "text": payload.get("text", ""),
        }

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
        if request.method == "GET":
            query = request.query_params.get("q") or request.query_params.get("query") or ""
            top_k_raw = request.query_params.get("top_k")
        else:
            try:
                body = await request.json()
            except Exception:
                body = {}
            query = str(body.get("q") or body.get("query") or body.get("text") or "")
            top_k_raw = body.get("top_k")

        try:
            top_k = int(top_k_raw) if top_k_raw is not None else 8
        except Exception:
            top_k = 8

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
        if request.method == "GET":
            chunk_id = request.query_params.get("id") or ""
        else:
            try:
                body = await request.json()
            except Exception:
                body = {}
            chunk_id = str(body.get("id") or "")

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
        results = _search_results(query, search_top_k_default)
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
    host = os.environ.get("MCP_HOST", "0.0.0.0")
    port = int(os.environ.get("MCP_PORT", "9291"))
    sse_path = os.environ.get("MCP_SSE_PATH", "/sse/")

    mcp = build_server()
    mcp.run(transport="sse", host=host, port=port, path=sse_path)


if __name__ == "__main__":
    main()
