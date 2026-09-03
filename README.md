# MCP Stack

This directory contains MCP-specific operational assets for the `ihv` retrieval stack:

- image definitions for the MCP server
- the retrieval source package and Kubernetes manifests
- helper scripts for running and validating the server
- documentation for deployment and usage

The MCP server entrypoint lives in [src/ihv/mcp_server.py](src/ihv/mcp_server.py), with
transport helpers split across [src/ihv/mcp_server_config.py](src/ihv/mcp_server_config.py),
[src/ihv/mcp_server_auth.py](src/ihv/mcp_server_auth.py), and
[src/ihv/mcp_server_http.py](src/ihv/mcp_server_http.py). Route registration stays in the HTTP
module, while [src/ihv/mcp_server_http_requests.py](src/ihv/mcp_server_http_requests.py) owns
authenticated request parsing and search/fetch response shaping; `mcp_server_config.py`
composes focused nested access and transport config objects instead of mixing them into one
flat surface.

The server requires FastMCP v3 and checks its registered `search` and `fetch` tools through the
public tool registry before startup; it does not inspect version-specific private registry
fields.

The retrieval implementation is organized by direct ownership:

- Chunk modules (`chunk_models.py`, `chunk_source.py`, `chunk_records.py`,
  `chunk_windowing.py`, `page_chunking.py`, and `artifact_chunking.py`) build normalized
  records for paper, code, image, and video indexers. `chunk_source.py` owns source
  normalization, stable document/chunk identity, shared item preparation, and titles;
  `scripts.time_helpers` owns the byte-compatible UTC projection of filesystem mtimes.
  `chunk_records.py` owns the typed source-specific field contract and canonical batch record
  envelope without a separate single-record builder. The former mixed `chunk_utils.py` module
  is removed. `qdrant_payloads.py` owns only shared dataclass/mapping serialization and
  defaults; `qdrant_payload_factories.py` adds direct paper hierarchy, code symbol, image, and
  video retrieval metadata.
- Code-source modules (`code_metadata.py` and `python_symbol_extraction.py`) own file metadata
  and Python AST extraction directly. Symbol extraction emits the canonical
  `chunk_models.CodeSymbolRecord`; there is no aggregate extraction module or duplicate symbol
  contract.
- Indexing modules (`embedding_config.py`, `embeddings.py`, `qdrant_transport.py`,
  `qdrant_embedded_upsert.py`, `indexing_state.py`, `indexing_runtime.py`, `indexer_cli_*.py`,
  `file_discovery.py`, and `subprocess_helpers.py`) own environment-backed embedding settings,
  FastEmbed execution/cache recovery, collection transport, embedded-batch upserts, state, CLI,
  and per-path processing. Raw environment values are parsed by the repository
  `scripts.environment` owner staged in every MCP image; there is no MCP-local parser facade.
  Image and video indexers consume `image_text.py` directly for optional Tesseract/BLIP
  extraction, while `image_metadata.py` owns Pillow availability and normalized source
  dimensions. The former mixed `qdrant_helpers.py` and `image_extract.py` modules are removed;
  the latter's unconsumed base64 encoder is also retired.
- Retrieval modules (`retrieval_config.py`, `retrieval_payloads.py`, `retrieval_filters.py`,
  `retrieval_candidates.py`, `retrieval_ranking.py`, `retrieval_bm25.py`,
  `retrieval_search.py`, and `retrieval_fetch.py`) own shared settings, normalized payload
  fields, Qdrant/path filtering, candidate records and dense/keyword collection, score
  normalization/fusion and reranking, BM25 refresh, cached search orchestration, and
  parent-aware fetch resolution. `bm25.py` exposes only its document and in-memory index
  contracts; generic score policy stays in `retrieval_ranking.py`. The MCP server composes
  `HybridSearch.search_results` and `fetch_retrieval_result` directly; there is no aggregate
  search/fetch or support facade.

## Layout

- `Dockerfile` - CPU image for the MCP server
- `Dockerfile.gpu` - shared runtime image; the API uses CPU embeddings while bounded batch
  indexers request the image's GPU support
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

Tool result payloads follow the OpenAI MCP shape and are returned as JSON-encoded text content.

## Build images

Build and push MCP images only inside Kubernetes. The helper uploads a minimal MCP build
context to S3 and submits the Kaniko Job template in
[k8s/build-mcp-image.kaniko.job.yaml](k8s/build-mcp-image.kaniko.job.yaml); the Job writes an
image archive in the cluster and pushes it with the shared retrying Skopeo publisher. The
default is the GPU image; select the CPU Dockerfile explicitly when needed:

```bash
TAG=20260609-mcp-gpu-fix bash mcp/scripts/build_mcp_image_in_k8s.sh

IMAGE_NAME=ihv-mcp \
DOCKERFILE=mcp/Dockerfile \
TAG=20260609-mcp-cpu \
bash mcp/scripts/build_mcp_image_in_k8s.sh
```

## Local development only

Create the repository virtualenv once, then run the server directly from the repository root:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=mcp/src ./.venv/bin/python -m ihv.mcp_server
```

For local defaults, create `mcp/.env` with the values you need from the environment-variable
list below, then export that file before starting the server.

This path is for isolated development and tests only. Production MCP runs in Kubernetes; do not
supervise a repository checkout with launchd or publish a workstation process through a tunnel.
The former MCP/ngrok LaunchAgent owners have been removed.

The ingestion and operational commands use package-owned `ihv.*` modules with the same explicit
local package path. The MCP server itself uses the canonical `ihv.mcp_server` package module;
container images provide the equivalent `/app/mcp/src` path themselves and stage the shared
time owner beside it.

The runtime dependency stays on supported FastMCP 3.4 releases: that line uses `joserfc` for
JWT verification and no longer imports deprecated `authlib.jose`. FastMCP 4 remains capped
until the repository deliberately adopts its MCP Python SDK 2 protocol boundary.

Useful environment variables:

- `QDRANT_URL` - Qdrant base URL
- `QDRANT_COLLECTION` - target collection name, default `ihv_chunks`
- `QDRANT_TIMEOUT_SECONDS` - request timeout shared by the MCP server and indexers; the nightly
  reference ingestion job uses 60 seconds for document replacement and batched upserts
- `FASTEMBED_CACHE_PATH` - optional shared `fastembed` cache root; protobuf recovery purges
  stale optimized models from here before retrying
- `EMBEDDING_THREADS` - optional `fastembed` thread count shared by the server and indexers
- `EMBEDDING_CUDA` - enable CUDA-backed embeddings with values such as `1` or `true`
- `EMBEDDING_DEVICE_IDS` - optional comma-separated GPU IDs for `fastembed`
- `EMBEDDING_BATCH_SIZE` - embedding batch size used by the papers/code/image/video indexers
- `MCP_HOST` - listen address, default `0.0.0.0`
- `MCP_PORT` - listen port, default `9291`
- `MCP_SSE_PATH` - SSE endpoint path, default `/sse/`
- `MCP_API_KEY` - API key required by the public Kubernetes deployment; optional only for local
  loopback development
- `MCP_API_KEY_HEADER` - header name for API key auth, default `x-api-key`
- `MCP_ALLOWED_CIDRS` - optional client network allowlist
- `MCP_ALLOWED_PATH_PREFIXES` - optional retrieval scoping by path prefix

All modules, classes, and public functions under `mcp/src/ihv/` carry Sphinx/Google-style
docstrings with full Args/Returns/Raises sections. The coverage includes the server
entrypoints, retrieval/auth helpers, chunk-building and request-authorization behavior, page
segmentation and embedding-runtime helpers, shared chunk dataclasses in
`mcp/src/ihv/chunk_models.py`, direct Qdrant transport, embedded-upsert and payload-factory
owners, chunk utility helpers (path normalization, ID generation, and chunk-record assembly),
and generic token estimation and sliding-window grouping under `chunk_windowing.py`.

## Deploy on Kubernetes

Qdrant and MCP now live under the same manifest subtree. Deploy these manifests:

- Qdrant 1.19.0 StatefulSet and restart CronJob: [k8s/qdrant.yaml](k8s/qdrant.yaml)
- MCP deployment: [k8s/mcp-gpu.yaml](k8s/mcp-gpu.yaml)
- Ingress: [k8s/ingress.yaml](k8s/ingress.yaml)

The Qdrant manifest includes a bi-daily safe restart CronJob for the singleton `qdrant`
StatefulSet. Instead of a bare `rollout restart`, it scales Qdrant to 0, waits for the old pod
to terminate, gives the `qdrant-storage` ReadWriteOnce volume time to detach cleanly, then
scales back to 1 so the pod stays under the namespace `<72h` freshness window without
re-triggering a cross-node attach race.

Typical deployment flow:

```bash
export MCP_API_KEY="$(openssl rand -hex 32)"
kubectl -n ihv-cenic create secret generic ihv-mcp-api-key \
  --from-literal=MCP_API_KEY="$MCP_API_KEY" \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl -n ihv-cenic apply -f mcp/k8s/qdrant.yaml
kubectl -n ihv-cenic apply -f mcp/k8s/mcp-gpu.yaml
kubectl -n ihv-cenic apply -f mcp/k8s/ingress.yaml
unset MCP_API_KEY
```

The checked-in MCP/Qdrant manifests also set `metadata.namespace: ihv-cenic` on namespaced
resources so applying them from a kubeconfig whose default namespace is `ordingj` cannot create
a second Qdrant stack or stale MCP ingress in the wrong namespace.

The manifest launches `python -m ihv.mcp_server` from the image's `mcp/src` package path, so if
you publish to your own registry update its image reference before applying it. The maintained
deployment uses the live GPU-capable artifact's immutable GitLab digest rather than the retired
Docker Hub `latest` reference, so the running package version stays explicit. The always-on API
does not request a GPU: a representative single-query CPU embedding takes about 0.18 seconds
and keeps the public search path responsive. The nightly reference-ingestion CronJob retains
its 4-CPU/10-GiB/GPU request because batch embedding is the resource-intensive path; those
resources exist only while the scheduled Job runs. The API excludes cross-site placement by
requiring Pod affinity with Qdrant; two otherwise healthy remote nodes timed out Pod-to-Service
retrieval traffic during the 2026-08-20 rollout. The batch indexer also maintains keyword
payload indexes for `chunk_level` and `doc_id`; these keep hierarchical searches and
per-document replacement from falling back to full scans. Because source ingestion is nightly,
the in-memory BM25 cache refreshes at most every six hours instead of rescanning all Qdrant
payload text every five minutes.

## Validate the deployment

Health check:

```bash
curl -fsS -i -H "x-api-key: <MCP_API_KEY>" https://<your-hostname>/health
```

SSE smoke test:

```bash
PYTHONPATH=mcp/src python -m ihv.smoke_mcp_sse --base-url https://<your-hostname>
```

Qdrant collection counts:

```bash
PYTHONPATH=mcp/src python -m ihv.qdrant_counts --url http://127.0.0.1:6333 \
  --collection ihv_chunks
```

For restart-CronJob validation, use `bash mcp/scripts/validate_mcp_restart_cronjob.sh`. The
helper now persists failed restart-job and deployment-rollout triage bundles under
`s3://ihv-cenic/_logs/job/...`, `s3://ihv-cenic/_logs/deployment/...`, or
`s3://ihv-cenic/_logs/statefulset/...` when the local shell has working AWS/S3 credentials.

## CephFS data plane (field upload infrastructure)

The field-data upload infrastructure has been consolidated into [`storage/`](../storage/) at
the repo root. The relevant manifests are:

- **CephFS WebDAV server**:
  [../storage/k8s/cephfs-webdav.yaml](../storage/k8s/cephfs-webdav.yaml) — serves the
  `ihv-data-cephfs` PVC over TLS WebDAV at `cephfs-ihv-cenic.nrp-nautilus.io`; credentials
  scaffold at
  [../storage/k8s/cephfs-webdav-credentials.yaml.example](../storage/k8s/cephfs-webdav-credentials.yaml.example).
- **Nightly S3 → CephFS CronJob**:
  [../storage/k8s/s3-to-cephfs-cronjob.yaml](../storage/k8s/s3-to-cephfs-cronjob.yaml) —
  `ihv-s3-to-cephfs-nightly` runs daily at 02:00 UTC, syncing `s3://ihv-cenic/IHV_UPLOAD/` into
  `/data/IHV_UPLOAD/` on the `ihv-data-cephfs` PVC. The manifest owns its ServiceAccount and
  Lease-lock RBAC.

This is the **primary field data upload path**: the backup machine syncs
`/Volumes/ihv-studio-ext/IHV-UPLOAD` to `s3://ihv-cenic/IHV_UPLOAD/`, and the CronJob mirrors
that prefix into CephFS nightly. See [../storage/README.md](../storage/README.md) for the full
workflow and one-time setup steps.

## Unsorted media sorter reports

The repo also includes an in-cluster sorter path for `IHV_UPLOAD/_unsorted`:

- Job template: [k8s/sort-unsorted-job.yaml](k8s/sort-unsorted-job.yaml)
- Launcher: [../scripts/trigger_sort_unsorted_job.sh](../scripts/trigger_sort_unsorted_job.sh)
- Sorter implementation:
  [../scripts/ihv_sorter/sort_unsorted_media_by_block.py](../scripts/ihv_sorter/sort_unsorted_media_by_block.py)

There is also a nightly CronJob installer for unattended runs at 01:00 Pacific time:

- CronJob template: [k8s/sort-unsorted-cronjob.yaml](k8s/sort-unsorted-cronjob.yaml)
- Installer:
  [scripts/install_sort_unsorted_cronjob.sh](scripts/install_sort_unsorted_cronjob.sh)

Both launchers source direct helper owners: `sort_unsorted_common.sh` provides defaults and the
checked-in template path, while `sort_unsorted_manifest.sh` renders, patches, and applies the
Job or CronJob manifest. Sorter source is baked into the immutable image; neither launcher
stages or mounts a source ConfigMap.

Each run publishes three artifacts under the configured output prefix, `_test/` by default:

- `SORTED_<date>.txt` for the human-readable routing report
- `unsorted_media_report.json` for the persistent machine-readable snapshot
- `unsorted_media_progress.json` for the periodically refreshed in-flight heartbeat payload

The Job first tries to download the previous `unsorted_media_report.json`, passes it to the
sorter for diffing, and then uploads the refreshed snapshot after the run. The JSON file
includes the current unsorted file/directory tree plus added, changed, and deleted entries
since the previous scan. In `s3://` mode it also retains a `media_metadata` cache keyed by S3
key plus ETag so unchanged objects can reuse previously derived capture-date metadata without a
fresh download. For the legacy CephFS-backed nightly run, the sorter also fingerprints each
logical set from the current and previous inventory. If a prior successful set record is
unchanged, it is copied into the new text and JSON reports; new, changed, or previously failed
sets are processed normally.

The sorter pod loads only `vineyard_block` polygons directly from the live PostGIS
`gis.map_catalog_boundaries` table. The source and type filter are fixed rather than
runtime-configurable, so a multi-block UgCS route boundary cannot become a sorting block. It
does not materialize, stage, or download a KMZ boundary archive.

When a folder-set has a sidecar GPS track, the sorter now aligns that track across every media
file in the folder instead of sampling a few files and projecting nearest-sample guesses across
the rest. If `--force-sidecar-and-metadata` is enabled, sampled embedded metadata still runs as
an overlay and can replace the sidecar-derived block for the sampled files.

Per-set report entries use the earliest file in the set to determine `Set created`. The sorter
prefers filename-derived dates first, then S3 `LastModified` (or filesystem mtime for local
runs), and only falls back to embedded capture metadata when the cheap paths are missing or a
cached embedded date already exists. Any metadata-versus-filename discrepancy larger than one
day is called out in the report payload. The change-summary section keeps only
added/changed/deleted counts and prints detail lines for actual discrepancies, so large scans
do not flood the plaintext report with per-file churn.

Assigned-block summaries now include raw counts as well as percentages, for example
`N (6/10, 60%)`. When `UNKNOWN` hits are at least as common as the strongest known block, or
when the top known blocks are tied, the set-level destination stays `UNKNOWN` and the report
adds a routing note instead of arbitrarily picking a block.

The checked-in Job and CronJob now upload the partial `SORTED_<date>.txt` report plus
`unsorted_media_progress.json` on a repeating heartbeat during long runs, which makes live
monitoring possible even while the sorter is still working through large S3 downloads.

Concrete manual run command from the repository root:

```bash
NAMESPACE=ihv-cenic \
S3_BUCKET=ihv-cenic \
CEPHFS_SOURCE_PATH=IHV_UPLOAD/_unsorted \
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

The sorter image is built from [Dockerfile.sort-unsorted](Dockerfile.sort-unsorted). It uses
checksum-verifying installs for current ExifTool, rclone, and AWS CLI v2; the ExifTool and
rclone logic lives in reusable repo-level installers. It also includes the sorter, shared
`ihv`, GIS, and map-ingestion packages needed at runtime. Build it through the in-cluster
Kaniko/Skopeo path so the image is `linux/amd64` and uses the same push Secret as the other
cluster images:

```bash
eval "$(IMAGE_NAME=ihv-sort-unsorted TAG=sorter-<tag> \
  DOCKERFILE=mcp/Dockerfile.sort-unsorted bash mcp/scripts/build_mcp_image_in_k8s.sh)"
```

Evaluate the emitted exports, then pass the immutable digest through `SORTER_IMAGE` when
launching the Job or installing the CronJob. The builder verifies the registry manifest before
emitting `MCP_IMAGE`; the mutable tag remains available as `MCP_IMAGE_TAG` for audit probes:

```bash
PYTHONPATH=mcp/src ./.venv/bin/python -m scripts.dev.gitlab_registry_v2_probe \
  --registry-repo ihv-cenic1/ihv/ihv-sort-unsorted \
  --tag "${MCP_IMAGE_TAG##*:}" \
  --layer-limit 0
```

Do not use `gitlab-registry.nrp-nautilus.io/ihv-cenic1/ihv/ihv-sort-unsorted:20260602-rclone1`
as an authoritative sorter image. Registry tag-list metadata still lists `20260417-rebuild1`
and `20260602-rclone1` under the `ihv-sort-unsorted` repository, but the tag-detail endpoint,
Docker registry v2 manifest endpoint, and the last observed cached digest all return `404`.
That pattern means the tag metadata is stale or the underlying manifest was deleted or garbage
collected; it is not a registry-auth failure, because the same push Secret can fetch current
manifests for `ihv-map-dagster` and `ihv-mcp-gpu`.

As of July 31, 2026, the live `ihv-sort-unsorted-nightly` CronJob uses immutable image
`gitlab-registry.nrp-nautilus.io/ihv-cenic1/ihv/ihv-sort-unsorted@sha256:ae801fc2b2b02f6ea923c78e0cfd17f77748ec57423fca8aa2fdb7a6d1cde5b7`.
Build Job `build-ihv-sort-unsorted-20260731-source-image-v2-100114` packaged the complete
source tree and passed its file-contract checks before the registry probe resolved that digest.
The CronJob no longer mounts `ihv-sort-unsorted-assets`.

The June 16, 2026 manual full run `ihv-sort-unsorted-manual-20260616-rclone2-gis1` completed on
`k8s-haosu-22.sdsc.optiputer.net` from the same image digest, processed 324 sets, reused 324
unchanged set records from the previous report, and uploaded `_test/SORTED_2026-06-16.txt`,
`_test/unsorted_media_report.json`, and `_test/unsorted_media_progress.json`.

The CronJob uses `schedule: "0 1 * * *"` with `timeZone: "America/Los_Angeles"`, which fires at
01:00 Pacific local time and follows daylight-saving changes automatically. The nightly Job has
a 10-hour active deadline to match the one-shot sorter template; the June 9, 2026 run hit the
old six-hour deadline before publishing a fresh heartbeat, leaving
`_test/unsorted_media_progress.json` at the previous June 2, 2026 successful run.

## Ingestion and indexing

The MCP server reads from Qdrant collections populated by package-owned retrieval indexing
commands under `mcp/src/ihv/`. From the repository root, run one as
`PYTHONPATH=mcp/src python -m ihv.<entrypoint>`. The supported entrypoints are:

- `ihv.index_papers`
- `ihv.index_code`
- `ihv.index_images`
- `ihv.index_videos`

The CLI modules own argument parsing and process exit behavior; `paper_indexer.py`,
`code_indexer.py`, `image_indexer.py`, and `video_indexer.py` own typed processing. The code
indexer composes `code_metadata.py` and `python_symbol_extraction.py` directly, and passes
their canonical `CodeSymbolRecord` values to chunking without an intermediate conversion. All
four indexers import modality payload factories directly from `qdrant_payload_factories.py`;
the JSONL point generator imports only the shared serializer from `qdrant_payloads.py`. Shared
CLI dispatch and the standard multiline `Indexing complete` summary for code, image, and video
commands remain in `indexer_cli_runner.py`; the PDF command keeps its explicit compact summary.
All four command modules bind one lazy shared `main` adapter, which constructs their local
parser for each invocation before handing the namespace to the artifact-specific typed request
mapper. The CLI runner maps every parser specification through one shared `IndexerRunSettings`
constructor for source directory, incremental state, Qdrant target, extension override, and
execution controls. Image, paper, and video extraction policy travels in an immutable
artifact-specific request instead of extending the shared settings or restoring long entrypoint
parameter lists. Discovery/config handoff, state/config persistence, and runtime orchestration
remain in `indexer_entrypoint_helpers.py`, `indexing_state.py`, and `indexing_runtime.py`.
`indexing_results.py` owns the shared processed-result projection and one typed unprocessed
builder; code, image, paper, video, and runtime callers select `skipped` or `failed` directly
while the result owner retains the zero-chunk and persisted-state contract. Indexer state
timestamps reuse the repository time owner while retaining their persisted explicit `+00:00`
offset.

For the lower-level paper data-preparation pipeline, use the same package-owned command shape
from the repository root:

```bash
PYTHONPATH=mcp/src python -m ihv.extract_papers --papers-dir papers --out data/pages.jsonl
PYTHONPATH=mcp/src python -m ihv.chunk_pages --pages data/pages.jsonl --out data/chunks.jsonl
PYTHONPATH=mcp/src python -m ihv.embed_chunks --chunks data/chunks.jsonl --out data/points.jsonl
PYTHONPATH=mcp/src python -m ihv.upsert_points --points data/points.jsonl
```

Each module owns one pipeline stage: PDF page extraction, page chunking, vector embedding, and
Qdrant upsert. The former direct paths under `mcp/scripts/` are retired.

Video media extraction is split by concern: `video_extract.py` owns ffmpeg/ffprobe frame work
and keyframe segments, while `video_transcription.py` owns audio extraction, Whisper
integration, and transcript segment normalization.

Nightly in-cluster reference ingestion is defined in
[k8s/reference-ingest-cronjob.yaml](k8s/reference-ingest-cronjob.yaml). Apply the manifest to
install the `ihv-reference-ingest-nightly` CronJob, its filter ConfigMap, and its durable
incremental-state claim:

```bash
kubectl -n ihv-cenic apply -f mcp/k8s/reference-ingest-cronjob.yaml
```

At 04:00 Pacific time, an rclone init container uses the dedicated `s3-readonly-credentials`
Secret to read `s3://ihv-cenic/IHV_UPLOAD/_reference/` directly into the shared `ihv-papers`
PVC. It does not use recursive `--fast-list`, so directory exclusions prune traversal instead
of enumerating every object below an excluded tree. The GPU indexer then runs
`ihv.index_papers` without `--force`; `/storage/data/reference_papers_state.json` on the
`ihv-index-state` CephFS claim allows unchanged PDFs to be skipped on later nights. The
required node affinity excludes `hcc-chase-shor-c4705.unl.edu`, whose failing GPU and NVLink
conditions caused Kubernetes admission to reject both pod attempts on September 3, 2026.

The `ihv-reference-ingest-config` ConfigMap owns ordered rclone filter rules. Exclusion rules
must appear before the PDF include rules. The default policy excludes Finder metadata and
`research-papers/_datasets/**`, then admits PDFs at the reference root and below any remaining
folder. Add another `- /relative/path/**` rule before the include rules to omit a folder, or an
exact `- /relative/path/file.pdf` rule to omit one file. `--delete-excluded` keeps the
dedicated local staging tree aligned when that policy changes; it does not delete S3 objects.

Trigger an immediate run without changing the schedule when validating a new filter or image:

```bash
kubectl -n ihv-cenic create job \
  --from=cronjob/ihv-reference-ingest-nightly \
  ihv-reference-ingest-manual-$(date -u +%Y%m%d%H%M%S)
```

## Related operational files

- Combined development container: [Dockerfile.combined](Dockerfile.combined)
- Development supervisor process definition: [supervisord.conf](supervisord.conf)
- Kubernetes deployment and ingestion assets: [k8s/](k8s/)
- Change log: [CHANGELOG.md](../CHANGELOG.md)
