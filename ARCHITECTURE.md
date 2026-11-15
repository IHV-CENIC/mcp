# Retrieval architecture

The MCP stack builds a retrieval projection of selected documents, code, images, and video.
Batch indexers extract searchable records and write them to Qdrant. The request server reads
that index through authenticated search and fetch. It does not index source files during a
request or serve as the authoritative source archive.

Use [the MCP guide](README.md) for build, deployment, indexing, and validation commands. The
[root architecture](../ihv/ARCHITECTURE.md) describes system relationships.
[Storage](../ihv/storage/ARCHITECTURE.md) owns durable source copies and recovery boundaries.

## Batch and request paths

```mermaid
flowchart LR
    subgraph Batch[Batch indexing]
        Sources[Selected source files] --> Extract[Source-specific extraction]
        Extract --> Chunks[Stable chunk records and metadata]
        Chunks --> Embed[FastEmbed batches]
        Embed --> Qdrant[Qdrant vectors and payloads]
        State[Incremental state and configuration] --> Extract
        Embed --> State
    end
    subgraph Requests[Authenticated request handling]
        Client[Client] --> Auth[API key and optional network policy]
        Auth --> Search[Hybrid search]
        Auth --> Fetch[Fetch stored context]
        Search --> Query[Query embedding]
        Query --> Qdrant
        Qdrant --> Candidates[Dense and keyword candidates]
        Candidates --> Rank[Fusion, parent deduplication, optional reranking]
        Rank --> Results[IDs, titles, and source URLs]
        Qdrant --> Fetch
        Fetch --> Context[Stored text and source metadata]
    end
```

The diagram separates writes from reads. Search can refresh a process-local BM25 cache from
stored Qdrant payloads. That refresh does not extract sources or publish indexed points.

## Source selection and extraction

The four indexers select papers, code, images, or video through typed requests and extension
filters. [File discovery](src/ihv/file_discovery.py) skips hidden paths, platform artifacts,
and common generated directories. A selection defines an indexing scope. It does not grant
permission to publish every file that exists in storage.

The [nightly reference Job](k8s/reference-ingest-cronjob.yaml) has a separate staging step. Its
read-only S3 credential pulls the approved reference prefix into the papers PVC. Ordered rclone
exclusions prune unwanted trees before the PDF include rules. Policy changes can remove
excluded files from that dedicated staging tree. They do not delete source S3 objects. The GPU
indexing stage then uses its durable incremental state to skip unchanged inputs.

| Source | Extraction owner                                                                                                                          | Searchable record                                    |
| ------ | ----------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| Papers | [PDF extraction](src/ihv/pdf_extract.py), [paper indexer](src/ihv/paper_indexer.py)                                                       | Page text and page references.                       |
| Code   | [Code metadata](src/ihv/code_metadata.py), [Python symbols](src/ihv/python_symbol_extraction.py), [code indexer](src/ihv/code_indexer.py) | Source text and symbol metadata.                     |
| Images | [Image metadata](src/ihv/image_metadata.py), [optional image text](src/ihv/image_text.py), [image indexer](src/ihv/image_indexer.py)      | Image dimensions and configured OCR or caption text. |
| Video  | [Frame extraction](src/ihv/video_extract.py), [transcription](src/ihv/video_transcription.py), [video indexer](src/ihv/video_indexer.py)  | Frame/keyframe and transcript segments.              |

PDF extraction preserves healthy pages when another page fails. It tries the bounded Poppler
fallback for a failed text extraction and retains diagnostics if both parsers fail. Image-only
pages remain empty in the normal PDF path. Automatic PDF OCR is not enabled. Separate image OCR
and caption options do not change that paper-indexing contract. Original files remain the
authority for figures, signatures, exact values, and other content that extracted text omits.
Failed text pages retain empty placeholders and their original page numbers. Reader creation or
page-enumeration errors can stop a document before per-page recovery. The paper indexer records
per-file failures through shared run state. The standalone page-JSONL command stops on document
errors and keeps earlier writes.

## Chunking, embeddings, and indexed state

[Chunk source identity](src/ihv/chunk_source.py) normalizes each source path and derives its
document identity. Stable chunk IDs include the document, chunk kind, and position.
[Page chunking](src/ihv/page_chunking.py) and [artifact chunking](src/ihv/artifact_chunking.py)
prepare source-specific records. Shared windowing estimates token sizes and retains overlap.
Typed [chunk records](src/ihv/chunk_records.py) keep identity, text, and metadata together.
Payload factories add paper hierarchy, code symbols, and image/video retrieval fields. PDF
paragraph windows preserve complete segments, so the token target is approximate. Parent
selection prefers positive page overlap, then the smallest tied span. Without positive overlap,
it chooses the first parent by start whose end reaches the child's start, or the final parent
if every parent ends earlier. Parent writes precede child writes.

[FastEmbed configuration](src/ihv/embedding_config.py) and the
[embedding runtime](src/ihv/embeddings.py) supply the model, device, cache, and batch settings.
[Embedded upsert](src/ihv/qdrant_embedded_upsert.py) learns vector width from the emitted
batch, prepares the collection, and replaces that document's previous points before writing new
points. This replacement is a sequence of operations, not an atomic snapshot of the whole
collection. Failed indexing must be assessed through its result and persisted state.

Qdrant stores vectors with text and source metadata. Hierarchical records can include narrow
child chunks and broader parent context. The reference indexer maintains payload indexes for
`chunk_level` and `doc_id` to support child selection and document replacement.

[The indexing runtime](src/ihv/indexing_runtime.py) owns discovery, configuration and execution
for all four artifact indexers. Each artifact supplies one request with its extraction policy.

[Indexing state](src/ihv/indexing_state.py) records document results and a configuration
signature. The runtime uses that state to decide which inputs need work. State publication uses
a flushed temporary JSON file and replacement. It is distinct from Qdrant persistence and from
source storage. A state file alone does not prove a usable or complete index.

The CLI modules own arguments and exit behavior. Typed paper, code, image, and video indexers
own extraction policy. Shared runtime, state, and embedded-upsert owners coordinate the batch.
The [README](README.md#ingestion-and-indexing) retains the entrypoints and lower-level paper
pipeline commands.

## Request-time retrieval

[HybridSearch](src/ihv/retrieval_search.py) owns the complete search pipeline:

1. Normalize the query and bound the requested result count.
2. Embed the query and collect dense candidates from Qdrant within the configured scope.
3. Merge keyword candidates from the optional BM25 cache.
4. Normalize dense and keyword scores, combine them with the configured keyword weight, and
   remove repeated parent contexts when hierarchy is enabled.
5. Optionally rerank a bounded candidate window, then return IDs, titles, and source URLs.

The [BM25 refresh owner](src/ihv/retrieval_bm25.py) reads stored payload text without vectors.
It caches the index in the request process and reuses the previous cache if refresh fails.
Deployment configuration sets its refresh interval. The optional reranker embeds candidate text
and compares it with the query vector. It preserves fused order on an embedding error. A failed
dense query returns no results. These fallbacks do not guarantee retrieval during a Qdrant
outage.

[Fetch](src/ihv/retrieval_fetch.py) retrieves a stored point by ID. With hierarchy enabled, it
promotes a child to its available parent. It then applies the source-path scope and formats the
stored text, page range, title, and source URL. Fetch does not reopen or re-extract the
original document. An absent, failed, or out-of-scope lookup returns no result.

Source selection and retrieval scope have different roles. Indexer filters choose what enters
the projection. Retrieval prefix filters constrain returned context. A shared project API key
does not create per-user document permissions.

## Server and deployment boundaries

[The server](src/ihv/mcp_server.py) composes FastMCP with the direct search and fetch owners.
Its two tools are `search(query)` and `fetch(id)`. Startup rejects unexpected tool names
through FastMCP's public registry. Tool results use JSON-encoded text content.
[HTTP routes](src/ihv/mcp_server_http.py) expose the same retrieval callbacks plus health and
SSE transport handling. Request parsing and response envelopes have a separate owner.

The shared [request authorizer](src/ihv/mcp_server_auth.py) protects tool invocations and HTTP
routes, including health. Production requires the configured API key. Optional CIDR policy adds
a network check. [ACCESS.md](../ihv/ACCESS.md#ihv-mcp-server) owns client access guidance. The
server exposes no indexing or source-mutation tool.

The request API uses CPU embeddings even when its packaged image supports GPU execution.
Bounded batch Jobs reserve GPU capacity separately. The maintained API deployment requires
placement with Qdrant to avoid the recorded cross-site retrieval failures. Qdrant and indexer
state use persistent claims. Model caches, the local BM25 cache, and staged files have separate
lifecycles.

Deployment manifests own placement, resources, images, and the coordinated restart. The
[deployment runbook](README.md#deploy-on-kubernetes) owns restart order, detach waits, recovery
markers, and regional handoff checks. The combined Qdrant/server container is a local option.
Production remains in Kubernetes. An available health endpoint does not prove source coverage
or successful search and fetch for a particular document.
