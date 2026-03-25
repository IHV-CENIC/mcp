# MCP Stack

This directory contains MCP-specific operational assets for the `ihv` retrieval stack:

- image definitions for the MCP server
- the retrieval source package and Kubernetes manifests
- helper scripts for running and validating the server
- documentation for deployment and usage

The server implementation lives in [src/ihv/mcp_server.py](src/ihv/mcp_server.py).

## Layout

- `Dockerfile` - CPU image for the MCP server
- `Dockerfile.gpu` - GPU-capable image for embedding-heavy workloads
- `Dockerfile.combined` - single-container local image bundling Qdrant and the MCP server
- `src/ihv/` - retrieval implementation package used by the MCP server and ingestion tools
- `k8s/` - Qdrant, MCP, ingress, and ingestion manifests for the retrieval stack
- `supervisord.conf` - process supervisor for the combined local container
- `scripts/run_mcp_server.py` - thin wrapper that boots `ihv.mcp_server`
- `scripts/smoke_mcp_sse.py` - end-to-end health and SSE smoke test
- `scripts/index_*.py` - ingestion entrypoints for papers, code, images, and video
- `scripts/qdrant_counts.py` - collection sizing helper for Qdrant validation
- `scripts/macos_bootstrap.sh` - local MCP + ngrok bootstrap for launchd
- `scripts/ngrok_tunnel.sh` - local ngrok tunnel helper for the MCP SSE endpoint
- `scripts/install_launchagent.sh` - install the macOS LaunchAgent for local MCP boot
- `scripts/uninstall_launchagent.sh` - uninstall the macOS LaunchAgent
- `.env.example` - example environment for local MCP/Qdrant configuration

## What the server exposes

The MCP server intentionally exposes only two tools:

- `search(query)`
- `fetch(id)`

Tool result payloads follow the OpenAI MCP shape and are returned as JSON-encoded text content.

## Build images

Build the CPU image from the repository root:

```bash
docker build -f mcp/Dockerfile -t ihv-mcp:latest .
```

Build the GPU image when embedding workloads should use ONNX Runtime GPU:

```bash
docker build -f mcp/Dockerfile.gpu -t ihv-mcp-gpu:latest .
```

Build the combined local image when you want Qdrant and the MCP server in one container:

```bash
docker build -f mcp/Dockerfile.combined -t ihv-mcp-combined:latest .
```

## Run locally

If your Python environment is already set up, run the server directly from the repository root:

```bash
python mcp/scripts/run_mcp_server.py
```

For local defaults, copy `mcp/.env.example` to `mcp/.env` and export any values you need from
that file before starting the server.

For macOS login-time local startup, use the moved launchd helpers:

```bash
sh mcp/scripts/install_launchagent.sh
```

Useful environment variables:

- `QDRANT_URL` - Qdrant base URL
- `QDRANT_COLLECTION` - target collection name, default `ihv_chunks`
- `MCP_HOST` - listen address, default `0.0.0.0`
- `MCP_PORT` - listen port, default `9291`
- `MCP_SSE_PATH` - SSE endpoint path, default `/sse/`
- `MCP_API_KEY` - optional API key requirement
- `MCP_API_KEY_HEADER` - header name for API key auth, default `x-api-key`
- `MCP_ALLOWED_CIDRS` - optional client network allowlist
- `MCP_ALLOWED_PATH_PREFIXES` - optional retrieval scoping by path prefix

## Deploy on Kubernetes

Qdrant and MCP now live under the same manifest subtree. Deploy with one of these manifests:

- Qdrant StatefulSet and restart CronJob: [k8s/qdrant.yaml](k8s/qdrant.yaml)
- CPU deployment: [k8s/mcp.yaml](k8s/mcp.yaml)
- GPU deployment: [k8s/mcp-gpu.yaml](k8s/mcp-gpu.yaml)
- Ingress: [k8s/ingress.yaml](k8s/ingress.yaml)

Typical CPU deployment flow:

```bash
kubectl apply -f mcp/k8s/qdrant.yaml
kubectl apply -f mcp/k8s/mcp.yaml
kubectl apply -f mcp/k8s/ingress.yaml
```

The manifests expect the image to contain `mcp/scripts/run_mcp_server.py`, so if you publish to
your own registry update the image reference in the selected manifest before applying it.

## Validate the deployment

Health check:

```bash
curl -fsS -i https://<your-hostname>/health
```

SSE smoke test:

```bash
python mcp/scripts/smoke_mcp_sse.py --base-url https://<your-hostname>
```

## Unsorted media sorter reports

The repo also includes an in-cluster sorter path for `IHV_UPLOAD/_unsorted`:

- Job template: [k8s/sort-unsorted-job.yaml](k8s/sort-unsorted-job.yaml)
- Launcher: [../scripts/trigger_sort_unsorted_job.sh](../scripts/trigger_sort_unsorted_job.sh)
- Sorter implementation:
  [../scripts/sort_unsorted_media_by_block.py](../scripts/sort_unsorted_media_by_block.py)

There is also a nightly CronJob installer for unattended runs at 01:00 Pacific time:

- CronJob template: [k8s/sort-unsorted-cronjob.yaml](k8s/sort-unsorted-cronjob.yaml)
- Installer:
  [scripts/install_sort_unsorted_cronjob.sh](scripts/install_sort_unsorted_cronjob.sh)

Each run publishes two artifacts under the configured output prefix, `_test/` by default:

- `SORTED_<date>.txt` for the human-readable routing report
- `unsorted_media_report.json` for the persistent machine-readable snapshot

The Job first tries to download the previous `unsorted_media_report.json`, passes it to the
sorter for diffing, and then uploads the refreshed snapshot after the run. The JSON file
includes the current unsorted file/directory tree plus added, changed, and deleted entries
since the previous scan.

Per-set report entries use the earliest file in the set to determine `Set created`. Embedded
capture metadata wins when available, filename-derived dates are preserved as hints, and any
metadata-versus-filename discrepancy larger than one day is called out in the report payload.
The change-summary section keeps only added/changed/deleted counts and prints detail lines for
actual discrepancies, so large scans do not flood the plaintext report with per-file churn.

Concrete manual run command from the repository root:

```bash
NAMESPACE=ihv-cenic \
S3_BUCKET=ihv-cenic \
S3_SOURCE_PREFIX=IHV_UPLOAD/_unsorted \
S3_OUTPUT_PREFIX=_test \
SAMPLE_DENSITY=10 \
FOLDER_DENSITY=10 \
bash scripts/trigger_sort_unsorted_job.sh
```

To install the nightly CronJob with the default `ihv-cenic` namespace and `_test/` output
prefix, run:

```bash
bash mcp/scripts/install_sort_unsorted_cronjob.sh
```

The CronJob uses `schedule: "0 1 * * *"` with `timeZone: "America/Los_Angeles"`, which fires at
01:00 Pacific local time and follows daylight-saving changes automatically.

## Ingestion and indexing

The MCP server reads from Qdrant collections populated by the retrieval indexing scripts under
`mcp/scripts/`. Common entrypoints include:

- `mcp/scripts/index_papers.py`
- `mcp/scripts/index_code.py`
- `mcp/scripts/index_images.py`
- `mcp/scripts/index_videos.py`
- [../scripts/list_nextcloud_share.py](../scripts/list_nextcloud_share.py)

For in-cluster paper ingestion, the repo includes
[k8s/ingest-gpu-job.yaml](k8s/ingest-gpu-job.yaml).

## Related operational files

- Combined local container: [Dockerfile.combined](Dockerfile.combined)
- Supervisor process definition: [supervisord.conf](supervisord.conf)
- macOS bootstrap helper: [scripts/macos_bootstrap.sh](scripts/macos_bootstrap.sh)
- ngrok helper: [scripts/ngrok_tunnel.sh](scripts/ngrok_tunnel.sh)
- LaunchAgent install helper: [scripts/install_launchagent.sh](scripts/install_launchagent.sh)
- LaunchAgent uninstall helper:
  [scripts/uninstall_launchagent.sh](scripts/uninstall_launchagent.sh)
- Change log: [CHANGELOG.md](../CHANGELOG.md)
