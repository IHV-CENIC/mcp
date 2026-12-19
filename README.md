# MCP Stack

**[MCP endpoint health](https://mcp-ihv-cenic.nrp-nautilus.io/health)** ·
[Client access guide](../ihv/ACCESS.md#ihv-mcp-server). API requests require a project-issued
API key.

This directory contains MCP-specific operational assets for the `ihv` retrieval stack:

- image definitions for the MCP server
- the retrieval source package and Kubernetes manifests
- helper scripts for running and validating the server
- documentation for deployment and usage

The server entrypoint lives in [src/ihv/mcp_server.py](src/ihv/mcp_server.py).
[ARCHITECTURE.md](ARCHITECTURE.md) describes source selection, extraction, chunking,
embeddings, Qdrant, ranking, and authenticated search/fetch. It separates batch indexing from
request-time retrieval and maps the implementation owners.

## Connect an LLM client

Use these settings in an MCP client that supports remote SSE and request headers:

| Setting                           | Value                                                |
| --------------------------------- | ---------------------------------------------------- |
| Server name                       | `ihv`                                                |
| Transport                         | SSE (HTTP + Server-Sent Events)                      |
| Server URL                        | `https://mcp-ihv-cenic.nrp-nautilus.io/sse/`         |
| Authentication header             | `x-api-key: <project-issued MCP API key>`            |
| Alternative authentication header | `Authorization: Bearer <project-issued MCP API key>` |
| Tools                             | `search(query)` and `fetch(id)`                      |

Ask a project maintainer for the MCP API key. It is separate from storage and database
credentials. Keep the key in a private environment variable or the client's secret store. Do
not commit it or put it in the server URL.

The server runs remotely. Client setup does not require Kubernetes access, Qdrant access, or a
local server build. The server currently uses SSE. Clients that require Streamable HTTP need an
SSE adapter or server transport support before they can connect. The client sections below
state which connections work with the current API-key authentication.

### API keys and OAuth credentials

IHV has no OAuth client ID, client secret, authorization endpoint, or token endpoint
configured. The MCP API key is not an OAuth client secret. Do not enter it in an OAuth
client-secret field.

Operators store the API key in Kubernetes Secret `ihv-mcp-api-key`, namespace `ihv-cenic`,
field `MCP_API_KEY`. External users must get their key from a project maintainer. Neither a
Gemini API key nor an OpenAI API key replaces this project credential.

| Client                                 | Current IHV connection                               |
| -------------------------------------- | ---------------------------------------------------- |
| Claude Code                            | SSE with an API-key header, as shown below           |
| Gemini CLI                             | SSE with an API-key header                           |
| ChatGPT custom MCP plugin              | Needs OAuth support for the authenticated IHV server |
| Gemini Enterprise custom MCP connector | Needs OAuth and Streamable HTTP support              |

### ChatGPT

The current IHV endpoint cannot complete ChatGPT's documented custom MCP authentication flow.
That flow offers OAuth, no authentication, or mixed OAuth/no authentication. It does not
document a field for the static API-key header used by IHV. Selecting no authentication does
not satisfy the IHV server's API-key requirement. Keep server authentication enabled. Do not
put the API key in the URL.

ChatGPT supports both SSE and streaming HTTP. Its transport can use the current SSE path. The
remaining server prerequisite is OAuth support and client registration or discovery. An
operator must provide the OAuth connection details before users can finish setup. Do not invent
a client ID or use the MCP API key as the client secret.

Once an operator provides an OAuth-enabled endpoint:

1. Open [ChatGPT Plugins](https://chatgpt.com/plugins). Select **+**, then **Add custom MCP
   server**.
2. Name the connection **IHV**. Under **Connection**, enter the operator-provided public HTTPS
   MCP URL.
3. Select **OAuth**. Use the supplied client credentials if manual registration is required,
   then complete sign-in.
4. Review the connection warning and select **Create as a plugin**. Check that discovery lists
   `search` and `fetch`.
5. Install the plugin. Start a new conversation, type `@`, select IHV, and try the
   [example request](#use-the-tools-with-an-llm).

These steps follow the
[OpenAI custom MCP guide](https://developers.openai.com/api/docs/guides/custom-mcp-server). The
current Plugins flow does not require enabling Developer Mode first. Workspace permissions can
restrict who creates connections. See the
[ChatGPT connection and permissions guide](https://help.openai.com/en/articles/12584461-connecting-custom-mcp-servers-in-chatgpt)
for current access rules and the legacy Apps interface.

These are setup instructions after the server prerequisite is complete. They do not establish a
tested ChatGPT connection to IHV.

### Gemini

Gemini Enterprise's custom MCP connector requires Streamable HTTP and offers OAuth or no
authentication. The current IHV SSE endpoint and API-key policy do not meet that connector's
requirements. An operator must add OAuth support and provide a Streamable HTTP endpoint before
connecting it. Creating a Google OAuth client alone does not add these features to the IHV
server.

The OAuth client ID and secret come from an app registered with the server's identity provider.
For Gemini Enterprise, register the redirect URI
`https://vertexaisearch.cloud.google.com/oauth-redirect`. The operator must also provide
authorization and token URLs and the required scopes. No such IHV OAuth credentials currently
exist. See
[Google's custom MCP setup guide](https://support.google.com/g/answer/17106276?hl=en). These
requirements describe Gemini Enterprise's connector, not every Gemini product.

Gemini CLI supports SSE and custom authentication headers. It can use the current IHV URL and
API-key header from the connection table above without OAuth. See the
[Gemini CLI MCP guide](https://geminicli.com/docs/tools/mcp-server/) for its SSE setup and
header options.

### Claude Code

Set `IHV_MCP_API_KEY` in the environment that starts Claude Code. Add this server entry to the
project's `.mcp.json`:

```json
{
  "mcpServers": {
    "ihv": {
      "type": "sse",
      "url": "https://mcp-ihv-cenic.nrp-nautilus.io/sse/",
      "headers": {
        "x-api-key": "${IHV_MCP_API_KEY}"
      }
    }
  }
}
```

Merge the entry with any existing servers. Start Claude Code and open `/mcp` to check the
connection. Enable the `ihv` tools when the client requests access. See the
[Claude Code MCP guide](https://code.claude.com/docs/en/mcp) for SSE settings and
environment-variable expansion.

Other clients use different configuration formats. Enter the connection settings above in the
client's MCP setup. Check that it supports both SSE and authentication headers before adding
the server.

### Python agents and connection check

Use the repository virtualenv with its installed FastMCP dependency. Set `IHV_MCP_API_KEY` in
the environment before running this check from the repository root:

```bash
./.venv/bin/python - <<'PY'
import asyncio
import json
import os

from fastmcp import Client
from fastmcp.client.transports import SSETransport


async def main():
    transport = SSETransport(
        "https://mcp-ihv-cenic.nrp-nautilus.io/sse/",
        headers={"x-api-key": os.environ["IHV_MCP_API_KEY"]},
    )
    async with Client(transport, timeout=30) as client:
        print("Tools:", [tool.name for tool in await client.list_tools()])
        result = await client.call_tool(
            "search", {"query": "Iron Horse Vineyard sensor data"}
        )
        payload = json.loads(result.content[0].text)
        results = payload["results"]
        print("Search matches:", len(results))
        if results:
            fetched = await client.call_tool("fetch", {"id": results[0]["id"]})
            record = json.loads(fetched.content[0].text)
            print("Fetch returned text:", bool(record["text"]))
        else:
            print("No matches. Fetch was not checked.")


asyncio.run(main())
PY
```

The tool list must contain `search` and `fetch`. A search without matches does not verify
retrieval or fetch. Python agents can use the same transport to call these tools and pass the
returned text to their model.

### Use the tools with an LLM

After connection, give the assistant a request such as:

> Use the IHV MCP server to find sensor data access instructions. Search first, fetch the
> relevant results, and cite their source URLs.

`search` returns IDs, titles, and source URLs. Pass a returned ID to `fetch` to get the text
and metadata. The tools read indexed project material. They do not query every live service or
change project data. Use source dates when judging whether a result describes the current
stack.

### Connection problems

- `Unauthorized` or HTTP `401`: check the API key and header on both SSE and session requests.
- HTTP `404` or `405`: check the `/sse/` path and select SSE transport.
- OAuth sign-in prompt: use API-key authentication if the client supports it. For ChatGPT or
  Gemini Enterprise, check the server prerequisites in their sections above.
- Healthy `/health` but failed tools: health alone does not verify authenticated MCP requests.
  Run the connection check above.
- Missing tools: check the server connection and enable its tools in the client.

## NRP Accounting in Codex

NRP hosts a read-only MCP server for historical resource usage. In Codex it appears as
`nrp-accounting`. Use `nrp-accounting` for cluster accounting and `ihv` for indexed project
material.
[Official NRP Accounting MCP guide](https://nrp.ai/documentation/userdocs/ai/accounting-mcp/)

Add the native Streamable HTTP endpoint to your local Codex configuration.

```sh
codex mcp add nrp-accounting --url https://nrp-accounting-mcp.nrp-nautilus.io/
codex mcp get nrp-accounting
```

The native endpoint accepts the connection without an API key. The key in the NRP guide applies
to the OpenAPI bridge. Start a new Codex session and use `/mcp` to check for the server. Ask
Codex to call `get_latest_data_date`, then request `get_namespace_summary` for `ihv-cenic` over
the last seven ingested days. Check the dates and units in the response.
[NRP native MCP access](https://nrp.ai/documentation/userdocs/ai/accounting-mcp/#native-mcp) ·
[Codex MCP setup](https://developers.openai.com/resources/docs-mcp)

### IHV accounting queries

- Compare daily `gpu` accounting for `ihv-cenic` before and after a change to reference
  indexing. Check the coordinator and GPU writer Job logs to identify which runs contributed.
- Compare `cpu` and `storage` accounting for `ihv-cenic` and `nrp-thingsboard` over the same
  date range. Report each resource in its returned unit.
- Use `top_nodes_for_namespace` to find the highest-usage nodes. Compare those node names with
  Nautilus topology labels when reviewing West placement.

For live Pod placement and backup Job status, query the cluster with `kubectl`. For S3
placement, check the configured endpoint and verify the destination copy.
[NRP Kubernetes access](https://nrp.ai/documentation/userdocs/start/getting-started/) ·
[NRP Ceph S3 pools](https://nrp.ai/documentation/userdocs/storage/ceph-s3/)

## Layout

- `Dockerfile` - CPU image for the MCP server
- `Dockerfile.gpu` - shared runtime image. The API uses CPU embeddings while bounded batch
  indexers request the image GPU support
- `Dockerfile.combined` - single-container local image bundling Qdrant and the MCP server
- `src/ihv/` - retrieval implementation package used by the MCP server and ingestion tools
- `k8s/` - Qdrant, MCP, ingress, and ingestion manifests for the retrieval stack
- `supervisord.conf` - process supervisor for the combined local container
- `src/ihv/mcp_server.py` - canonical package entrypoint for the MCP server
- `src/ihv/smoke_mcp_sse.py` - end-to-end health and SSE smoke test
- `src/ihv/index_*.py` - ingestion entrypoints for papers, code, images, and video
- `src/ihv/qdrant_counts.py` - collection sizing helper for Qdrant validation
- `.env` - optional untracked local environment file for MCP/Qdrant defaults

## What the server exposes

The MCP server intentionally exposes only two tools:

- `search(query)`
- `fetch(id)`

Tool result payloads follow the OpenAI MCP shape. The server returns them as JSON-encoded text
content.

## Build images

Build and push MCP images only inside Kubernetes. The helper uploads a minimal MCP build
context to S3. It submits the Kaniko Job template in
[shared build Job](../ihv/k8s/jobs/build-support-image.job.yaml). The Job writes an image
archive in the cluster and pushes it with the shared retrying Skopeo publisher. The default is
the GPU image. Select the CPU Dockerfile explicitly when needed:

```bash
TAG=20260609-mcp-gpu-fix bash scripts/build_mcp_image_in_k8s.sh

IMAGE_NAME=ihv-mcp \
DOCKERFILE=Dockerfile \
TAG=20260609-mcp-cpu \
bash scripts/build_mcp_image_in_k8s.sh
```

## Local development only

Create the repository virtualenv once, then run the server directly from the repository root:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=src:../ihv ./.venv/bin/python -m ihv.mcp_server
```

For local defaults, create `.env` with the values we need. The environment-variable list below
names them. Export that file before we start the server.

This path is for isolated development and tests only. Production MCP runs in Kubernetes. Do not
supervise a repository checkout with launchd or publish a workstation process through a tunnel.
This repository no longer carries the former MCP/ngrok LaunchAgent owners.

MCP commands use package-owned `ihv.*` modules with the explicit local package path. The MCP
server uses the canonical `ihv.mcp_server` package module. The image context has the same
layout as this repository. Each image copies `src/` to `/app/src` and the shared IHV helpers to
`/app/common`. It sets `PYTHONPATH=/app/src:/app`, so manifests do not set the package path.
Video tools import `common.io.subprocess_helpers`. This helper belongs to IHV, and MCP consumes
it. COLMAP, Dagster and core operational commands do not need the MCP source tree. A standalone
MCP checkout must retain its declared common dependencies in its source and image contexts.

The runtime dependency stays on supported FastMCP 3.4 releases. That line uses `joserfc` for
JWT verification. It no longer imports deprecated `authlib.jose`. FastMCP 4 remains capped
until the repository deliberately adopts its MCP Python SDK 2 protocol boundary.

Useful environment variables:

- `QDRANT_URL` - Qdrant base URL
- `QDRANT_COLLECTION` - target collection name, default `ihv_chunks`
- `QDRANT_TIMEOUT_SECONDS` - request timeout shared by the MCP server and indexers. The nightly
  reference ingestion job uses 60 seconds for document replacement and batched upserts
- `FASTEMBED_CACHE_PATH` - optional shared `fastembed` cache root. Protobuf recovery purges
  stale optimized models from here before retrying
- `EMBEDDING_MODEL` - `fastembed` model name, default `BAAI/bge-base-en-v1.5`
- `EMBEDDING_THREADS` - optional `fastembed` thread count shared by the server and indexers
- `EMBEDDING_CUDA` - enable CUDA-backed embeddings with values such as `1` or `true`
- `EMBEDDING_DEVICE_IDS` - optional comma-separated GPU IDs for `fastembed`
- `EMBEDDING_BATCH_SIZE` - embedding batch size used by the papers/code/image/video indexers
- `MCP_HOST` - listen address, default `0.0.0.0`
- `MCP_PORT` - listen port, default `9291`
- `MCP_SSE_PATH` - SSE endpoint path, default `/sse/`
- `MCP_API_KEY` - API key required by the public Kubernetes deployment. Optional only for local
  loopback development
- `MCP_API_KEY_HEADER` - header name for API key auth, default `x-api-key`
- `MCP_ALLOWED_CIDRS` - optional client network allowlist
- `MCP_ALLOWED_PATH_PREFIXES` - optional retrieval scoping by path prefix

All modules, classes, and public functions under `src/ihv/` carry Sphinx/Google-style
docstrings with full Args/Returns/Raises sections. The coverage includes:

- the server entrypoints, retrieval/auth helpers, chunk-building, and request-authorization
  behavior
- page segmentation and embedding-runtime helpers
- the shared chunk dataclasses in `src/ihv/chunk_models.py`
- direct Qdrant transport plus the embedded-upsert and payload-factory owners
- chunk utility helpers for path normalization, ID generation, and chunk-record assembly
- generic token estimation and sliding-window grouping under `chunk_windowing.py`

## Deploy on Kubernetes

Qdrant and MCP now live under the same manifest subtree. Deploy these manifests:

- Qdrant 1.19.0 StatefulSet and restart CronJob: [k8s/qdrant.yaml](k8s/qdrant.yaml)
- MCP deployment: [k8s/mcp-gpu.yaml](k8s/mcp-gpu.yaml)
- Ingress: [k8s/ingress.yaml](k8s/ingress.yaml)

The Qdrant StatefulSet prefers West compute. The MCP Pod must share Qdrant's node because
cross-site API traffic has timed out. The scheduled safe restart CronJob scales MCP to zero
before it stops Qdrant. It waits for both old Pods to terminate and gives the ReadWriteOnce
claims 300 seconds to detach. It starts Qdrant, then MCP, and checks that both Pods are Ready
on the same node. It does not issue a bare `rollout restart`. The restart keeps the Pods under
the namespace `<72h` freshness window without a cross-node attach race. It starts a normal
restart when each workload has one replica. It marks Qdrant with the Job name before scaling
either workload down. A replacement Pod resumes only when that Job owns the marker; it finishes
the Qdrant restart even if the first Pod stopped only MCP. A new Job will not start a workload
that was stopped for maintenance or failover. The Job permits six retries and waits for a prior
Pod to terminate before replacing it. It gives a terminating Pod 1500 seconds to finish its
cleanup. If the restart fails, it tries to restore Qdrant after a detach wait and then restores
MCP to one replica. It keeps the first error if recovery also fails. Check the Job log, marker,
and both replica counts after a failed run or a deleted Job. Before a planned regional handoff,
suspend the restart CronJob. Wait for any active restart Job to finish and clear its marker.
Then fence the West writer.

Typical deployment flow:

```bash
export MCP_API_KEY="$(openssl rand -hex 32)"
kubectl -n ihv-cenic create secret generic ihv-mcp-api-key \
  --from-literal=MCP_API_KEY="$MCP_API_KEY" \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl -n ihv-cenic apply -f k8s/qdrant.yaml
kubectl -n ihv-cenic apply -f k8s/mcp-gpu.yaml
kubectl -n ihv-cenic apply -f k8s/ingress.yaml
unset MCP_API_KEY
```

The checked-in MCP/Qdrant manifests also set `metadata.namespace: ihv-cenic` on namespaced
resources. A kubeconfig with `ordingj` as its default namespace therefore cannot create a
second Qdrant stack. It also cannot create a stale MCP ingress in the wrong namespace.

The manifest launches `python -m ihv.mcp_server` from the image `/app/src` package path. Update
its image reference before we apply it to our own registry. The maintained deployment uses the
immutable GitLab digest of the live GPU-capable artifact. It does not use a Docker Hub `latest`
tag, so the running package version stays explicit.

The always-on API does not request a GPU. A representative single-query CPU embedding takes
about 0.18 seconds and keeps the public search path responsive. The nightly reference-ingestion
CronJob retains its 4-CPU/10-GiB/GPU request because batch embedding is the resource-intensive
path. Those resources exist only while the scheduled Job runs.

The API excludes cross-site placement by requiring Pod affinity with Qdrant. Two otherwise
healthy remote nodes timed out Pod-to-Service retrieval traffic during the 2026-08-20 rollout.
The batch indexer also maintains keyword payload indexes for `chunk_level` and `doc_id`. These
keep hierarchical searches and per-document replacement from falling back to full scans. Source
ingestion is nightly. The in-memory BM25 cache therefore refreshes at most every six hours. It
no longer rescans all Qdrant payload text every five minutes.

## Validate the deployment

Health check:

```bash
curl -fsS -i -H "x-api-key: <MCP_API_KEY>" https://<your-hostname>/health
```

For the authenticated public service, use the Python connection check above. The existing SSE
smoke helper does not send an API key. Use it only with an isolated local server without
authentication:

```bash
PYTHONPATH=src:../ihv python -m ihv.smoke_mcp_sse --base-url http://127.0.0.1:9291
```

Qdrant collection counts:

```bash
PYTHONPATH=src:../ihv python -m ihv.qdrant_counts --url http://127.0.0.1:6333 \
  --collection ihv_chunks
```

The command reports the collection total, exact child and parent counts, and the remaining
unlabeled count. It requests an exact total only when collection metadata omits the count.

For restart-CronJob validation, use `bash scripts/validate_mcp_restart_cronjob.sh`. The helper
now persists failed restart-job and deployment-rollout triage bundles under
`s3://ihv-cenic/_logs/job/...`, `s3://ihv-cenic/_logs/deployment/...`, or
`s3://ihv-cenic/_logs/statefulset/...` when the local shell has working AWS/S3 credentials.

## CephFS data plane (field upload infrastructure)

[`storage/`](../ihv/storage/) at the repo root now owns the field-data upload infrastructure.
The relevant manifests are:

- **CephFS WebDAV server**:
  [../storage/k8s/cephfs-webdav.yaml](../ihv/storage/k8s/cephfs-webdav.yaml) serves the
  `ihv-data-cephfs` PVC over TLS WebDAV at `cephfs-ihv-cenic.nrp-nautilus.io`. Credentials
  scaffold at
  [../storage/k8s/cephfs-webdav-credentials.yaml.example](../ihv/storage/k8s/cephfs-webdav-credentials.yaml.example).
- **Nightly S3 → CephFS CronJob**:
  [../storage/k8s/s3-to-cephfs-cronjob.yaml](../ihv/storage/k8s/s3-to-cephfs-cronjob.yaml)
  holds `ihv-s3-to-cephfs-nightly`. It runs daily at 02:00 UTC, syncing
  `s3://ihv-cenic/IHV_UPLOAD/` into `/data/IHV_UPLOAD/` on the `ihv-data-cephfs` PVC. The
  manifest owns its ServiceAccount and Lease-lock RBAC.

This is the **primary field data upload path**. The backup machine syncs
`/Volumes/ihv-studio-ext/IHV-UPLOAD` to `s3://ihv-cenic/IHV_UPLOAD/`. The CronJob mirrors that
prefix into CephFS nightly. See [../storage/README.md](../ihv/storage/README.md) for the full
workflow and one-time setup steps.

## Core IHV operations

The media sorter belongs to [core ingestion](../ihv/ingestion/sorter/README.md). Its image,
launcher helpers, Job and CronJob templates are maintained there. The shared Kubernetes
image-build driver and Job template belong to `k8s/`. They also publish the archive-publisher
image without importing MCP source. Project-wide background research belongs to the IHV root.

## Ingestion and indexing

The MCP server reads from Qdrant collections populated by package-owned retrieval indexing
commands under `src/ihv/`. From the repository root, run one as
`PYTHONPATH=src:../ihv python -m ihv.<entrypoint>`. The supported entrypoints are:

- `ihv.index_papers`
- `ihv.index_code`
- `ihv.index_images`
- `ihv.index_videos`

See [the batch design](ARCHITECTURE.md#chunking-embeddings-and-indexed-state) for CLI, typed
indexer, state, and Qdrant ownership. The commands below retain the lower-level paper pipeline.

For the lower-level paper data-preparation pipeline, use the same package-owned command shape
from the repository root:

```bash
PYTHONPATH=src:../ihv python -m ihv.extract_papers --papers-dir papers --out data/pages.jsonl
PYTHONPATH=src:../ihv python -m ihv.chunk_pages --pages data/pages.jsonl --out data/chunks.jsonl
PYTHONPATH=src:../ihv python -m ihv.embed_chunks --chunks data/chunks.jsonl --out data/points.jsonl
PYTHONPATH=src:../ihv python -m ihv.upsert_points --points data/points.jsonl
```

Each module owns one pipeline stage: PDF page extraction, page chunking, vector embedding, and
Qdrant upsert. No direct path under `scripts/` does this work.

PDF extraction preserves text from healthy pypdf pages. If one page raises an extraction error,
the extractor tries Poppler `pdftotext` for that page with a 20-second timeout. The CPU, GPU,
and combined images include Poppler. If both parsers fail, the extractor retains an empty page
and its diagnostic while preserving later pages. Image-only pages stay empty. OCR qualification
and dated recovery evidence belong under `tmp/tasks/mcp/`.

The maintained nightly image has native parser and CUDA qualification. The scoped recovery adds
verified search text for five image-only inputs and repairs one malformed font page. The
original PDFs remain the authority for figures, tables, signatures, and exact model numbers.
The OCR text is a one-off recovery input. Automatic OCR remains disabled. See the
[qualification record](../ihv/tmp/tasks/mcp/reference-extraction-2026-10-10.md) for source
dispositions and verified production readback.

Two modules split video media extraction. The `video_extract.py` module owns ffmpeg/ffprobe
frame work and keyframe segments. The `video_transcription.py` module owns audio extraction,
Whisper integration, and transcript segment normalization.

[k8s/reference-ingest-cronjob.yaml](k8s/reference-ingest-cronjob.yaml) defines nightly
in-cluster reference ingestion. Apply the manifest to install the
`ihv-reference-ingest-nightly` CronJob, its filter ConfigMap, and its durable incremental-state
claim:

```bash
kubectl -n ihv-cenic apply -f k8s/reference-ingest-cronjob.yaml
```

At 04:00 Pacific time, an rclone init container uses the dedicated `s3-readonly-credentials`
Secret to read `s3://ihv-cenic/IHV_UPLOAD/_reference/` directly into the shared `ihv-papers`
PVC. It does not use recursive `--fast-list`, so directory exclusions prune traversal instead
of enumerating every object below an excluded tree. The GPU indexer then runs
`ihv.index_papers` without `--force`. The `/storage/data/reference_papers_state.json` file on
the `ihv-index-state` CephFS claim lets later nights skip unchanged PDFs. The required node
affinity excludes `hcc-chase-shor-c4705.unl.edu`. Its failing GPU and NVLink conditions made
Kubernetes admission reject both pod attempts on September 3, 2026.

Use the read-only checkpoint check after source synchronization. Pass the same directory,
checkpoint, and chunking settings as the indexer.

```bash
python -m ihv.check_reference_index \
  --papers-dir /storage/papers \
  --state /storage/data/reference_papers_state.json \
  --target-tokens 300 --overlap-tokens 50 \
  --parent-target-tokens 1200 --parent-overlap-tokens 150
```

The JSON result gives the PDF count, reusable count, indexing count, and checkpoint error
count. `needs_indexing` includes configuration changes and requested collection recreation.
Before skipping indexing, confirm that `needs_indexing` is false, `checkpoint_errors` is zero,
and the PDF count matches the synchronized source count. Check Qdrant health separately. The
command reads the local checkpoint and file metadata without opening the embedding or Qdrant
clients.

To qualify the CPU-only preflight, render a standalone Job with the published CPU image digest.
The renderer uses the nightly writer's source filter and indexing arguments.

```bash
python scripts/render_reference_ingest_preflight.py \
  --name ihv-reference-preflight-check --cpu-image "$CPU_IMAGE" > reference-preflight.json
```

The Job runs rclone in dry-run mode with the papers claim mounted read-only. A source or
checkpoint change produces an `index` action. A `skip` action requires matching PDF paths,
reusable checkpoint entries, and a green Qdrant collection with both keyword indexes. The
standalone Job reports the action.

Render the suspended nightly coordinator with its Role and RoleBinding.

```bash
python scripts/render_reference_ingest_preflight.py \
  --name ihv-reference-ingest-coordinator --cpu-image "$CPU_IMAGE" \
  --nightly-service-account ihv-reference-ingest-coordinator > reference-coordinator.json
```

The coordinator CronJob uses the schedule of `ihv-reference-ingest-nightly`. Its init
containers run the rclone dry run, ensure the Qdrant keyword indexes, and write the preflight
action to a file. These containers have no API token. The coordinator container gets the
schedule time from its own Job name. The CronJob controller ends each Job name with the
schedule time in Unix minutes, so that time also gives the writer Job name.

After the cutover, the writer CronJob creates each Job with `suspend: true`. A suspended Job
has no Pod and requests no GPU. For an `index` action, the coordinator sends one patch that
sets `suspend: false` and adds the `ihv-cenic.org/reference-action` annotation. For a `skip`
action, the patch adds only the annotation, and the Job stays suspended. A retry reports the
recorded action and does not patch again.

The coordinator patches only a writer Job that never started and that matches the current
CronJob template. Each patch includes the Job's `resourceVersion`, so Kubernetes rejects it if
the Job changed after that check.

The rendered Role lets [the coordinator account](k8s/reference-coordinator-account.yaml) read
the writer CronJob and read or patch the listed writer Job names. The account cannot create,
delete, or list Jobs, and it cannot read or patch any other Job. Kubernetes rejects a Job patch
that changes the image, command, volumes, or service account of the Pod template. A holder of
the token can still start or suspend a listed writer Job, or change its deadline and retry
limit. Before that Job first starts, the holder can also change its labels, annotations, node
selection, and tolerations. This design needs no cluster-scoped admission policy.

Kubernetes cannot match a name pattern, so the Role lists the writer Job names for 400 days
from `--access-start`. Its `ihv-cenic.org/writer-jobs-until` annotation gives the last listed
schedule time. Render the Role again before that time. Apply the new Role. After that time, the
coordinator gets HTTP 403 and fails. After each Kubernetes upgrade and at each renewal, repeat
the suspended probe Job check. The check must show that a patch still cannot change the image
or command.

After the cutover, the writer CronJob uses `concurrencyPolicy: Replace`, so the next schedule
removes a skipped Job. A started writer ends before that time. The coordinator starts at most 6
hours late and stops after 1 hour, and the writer deadline is 12 hours.

Use this order for qualification and cutover. Steps 4 to 6 must start at least 6 hours after a
04:00 Pacific run and end before the next. If step 6 is earlier, the coordinator starts a late
run for that night and fails.

1. Apply `k8s/reference-coordinator-account.yaml`.
2. Apply the rendered Role, RoleBinding, and coordinator CronJob. The CronJob stays suspended.
3. Qualify both actions against a test writer CronJob that creates suspended CPU Jobs. Render
   its check coordinator and Role with `--target-writer` and another `--name`. Do not use the
   GPU writer CronJob for this step.
4. In `k8s/reference-ingest-cronjob.yaml`, set `concurrencyPolicy: Replace`. Set
   `suspend: true` in the Job template.
5. Apply that file.
6. Set `suspend: false` on the coordinator CronJob.
7. Move the IHV stale-run alert from the writer CronJob to the coordinator CronJob. On a skip
   night, the writer CronJob records no successful Job.
8. Add the coordinator CronJob to the IHV failed-run and near-deadline alerts. Keep the writer
   CronJob in both alerts. The near-deadline rule ignores a suspended Job, because that Job has
   no start time.

The `ihv-reference-ingest-config` ConfigMap owns ordered rclone filter rules. Exclusion rules
must appear before the PDF include rules. The default policy excludes Finder metadata and
`research-papers/_datasets/**`, then admits PDFs at the reference root and below any remaining
folder. Add another `- /relative/path/**` rule before the include rules to omit a folder. Add
an exact `- /relative/path/file.pdf` rule to omit one file. The `--delete-excluded` flag keeps
the dedicated local staging tree aligned when that policy changes. It does not delete S3
objects.

Trigger an immediate run without changing the schedule when validating a new filter or image:

```bash
MANUAL_JOB="ihv-reference-ingest-manual-$(date -u +%Y%m%d%H%M%S)"
kubectl -n ihv-cenic create job --from=cronjob/ihv-reference-ingest-nightly "$MANUAL_JOB"
```

After the cutover, a Job from this CronJob starts suspended. Start the manual Job by name:

```bash
kubectl -n ihv-cenic patch job "$MANUAL_JOB" --type=merge -p '{"spec":{"suspend":false}}'
```

## Related operational files

- Combined development container: [Dockerfile.combined](Dockerfile.combined)
- Development supervisor process definition: [supervisord.conf](supervisord.conf)
- Kubernetes deployment and ingestion assets: [k8s/](k8s/)
- Change log: [CHANGELOG.md](CHANGELOG.md)

## Standalone checkout

Keep this repository beside `ihv`. Set `IHV_DIR` when core IHV is at another path. The runtime
imports five shared files listed in `ihv-dependencies.json`. Image contexts copy those files
from IHV. They do not depend on an old `ihv/mcp` directory.

Run `make all` for format, lint, type, manifest, shell and retrieval checks. Tests also use
shared fixtures from `IHV_DIR/tests`. Lint reads the files that git tracks, so it checks each
new file of ours after `git add` and skips files that tools and editor extensions write. Mark
imported third-party files with `ihv-lint-exclude` in `.gitattributes`, as in IHV. Mypy leaves
out `tests/`, also as in IHV. IHV `dev/tools/lint_scope.py` writes `.prettierignore`,
`.markdownlint-cli2.jsonc`, and the Ruff `extend-exclude` block from `.gitignore` and
`.gitattributes`, so editors skip the same files. Do not edit them. After a change to either
source file, run `python3 dev/tools/lint_scope.py write --repo ../mcp` in IHV. `make lint`
fails when a list is stale, or when Prettier or Ruff would read other files than the marks
allow. Run `make plan IMAGE=mcp` to export and hash CPU image inputs without cluster calls.
`mcp-gpu` and `mcp-combined` select the other recipes. Use `make publish IMAGE=mcp-gpu` for
native Kubernetes publication. The paired IHV checkout owns cluster build controls and registry
authentication.

CI uses the IHV project runner with the `ihv-review-images` tag. The runner has one job slot
for both projects, so IHV and MCP CI jobs run one at a time. A pipeline starts only on `main`,
and only from GitLab's Run pipeline form or the pipeline API. A push does not start a pipeline.
Set `REVIEW_IMAGE_FILTER` to `mcp`, `mcp-gpu`, or `mcp-combined` to build one image. The CI
configuration pins its IHV revision.

Local `.env`, API-key secrets and Qdrant data remain untracked. Existing deployed images and
storage keep their current identities.

The [container-layout migration](TODO.md) tracks the later image rebuild and controlled
rollout.

Canonical repository: [GitLab](https://gitlab.nrp-nautilus.io/ihv-cenic1/mcp). The
[GitHub mirror](https://github.com/joeording3/mcp) is private, matching the IHV mirror.
