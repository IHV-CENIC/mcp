# Changelog

## 2026-12-29

- The `Dockerfile` and `Dockerfile.combined` images stay on Python 3.14.7. On December 29 each
  package of the image had a Python 3.15 wheel for Linux, except `onnxruntime`: its newest
  release, 1.32.0, has wheels for Python 3.11 to 3.14 only, and `fastembed` needs it. A comment
  above each `FROM` line gives the reason.

- The `ihv-mcp-restart` and `qdrant-restart` CronJobs take the `core-services` hostname list of
  the IHV registry, with the standard placement: they prefer `us-west` and require a North
  America region. Before, their Pods could run on any node, also on one that broke our
  workloads. `scripts/check_node_policy.py` now also writes the list of `k8s/mcp-gpu.yaml`.

## 2026-12-23

- `.claude/skills` links to `../../ihv/.claude/skills`, so a Claude Code session in this
  checkout loads the IHV project skills, such as `land`, `run-job`, and `alert-audit`. The
  skills serve this repository as much as IHV, and the IHV checkout holds their tools.
  `.gitattributes` marks the link `ihv-lint-exclude`, so lint leaves it out. In a clone without
  IHV beside it, the link leads nowhere. The image builds copy only named folders, so they
  leave it out.

## 2026-12-22

- `ihv-mcp-restart` and `qdrant-restart` run failure runtime `5f7f81ed`. It posts the warning
  digest to Slack as Slack blocks, and the alerts of the restart senders do not change. We
  applied only the two CronJobs at 06:34 UTC on December 23, after `kubectl diff` showed only
  their image lines.

- `ihv-mcp-restart` and `qdrant-restart` run failure runtime `da4099db`. Its Slack sender names
  each bot post from the subject labels, gives it an icon for its kind, and marks the first
  post of a recovered thread with a check mark. A delivery validation on this image passed at
  02:35 UTC on December 23. We applied only the two CronJobs at 02:50 UTC, after `kubectl diff`
  showed only their image lines.

- `ihv-mcp-restart` and `qdrant-restart` run failure runtime `b47af98f`. Its alert sender
  writes each subject as labels, a readable title, and the start time, such as
  `[CRITICAL][IHV][ihv-cenic] CronJob - IHV MCP Restart [Dec 22 14:18 PST]`. The IHV probe and
  a delivery validation passed on December 23. We applied only the two CronJobs at 01:43 UTC on
  December 23, after `kubectl diff` showed only their image lines.
- We applied `k8s/qdrant.yaml` and `k8s/reference-ingest-cronjob.yaml` at 00:27 UTC on
  December 23. Only the two node lists changed. Qdrant was Ready again in 55 seconds on its old
  node, so the MCP API stayed with it and did not restart. A second diff was empty, and an API
  search returned hits.
  [Apply](../ihv/tmp/tasks/k8s/alert-threads-1222/README.md#the-mcp-node-class-apply)
- `scripts/check_node_policy.py` renders the node exclusion lists of `k8s/qdrant.yaml` and
  `k8s/reference-ingest-cronjob.yaml` from the IHV node classes, and `--write` writes them. It
  failed before, because `sync` looked for the IHV registry in this repo, so `make lint` and
  the Qdrant placement test failed. Both lists now equal their IHV profiles. A new test keeps
  each marked manifest in the target list.
- `ihv-mcp-restart` and `qdrant-restart` run failure runtime `4b7e7e8e`. Its alert sender keeps
  each alert in one email thread, and it gives a critical alert its own subject. The IHV probes
  and a delivery validation passed on December 22. We applied only the two CronJobs at 22:22
  UTC, after `kubectl diff` showed only their image lines.
- `ihv-mcp-restart` and `qdrant-restart` run failure runtime `94a67d78`. It differs from
  `c4ffff29` only in the IHV node exclusion scripts that the IHV restart CronJobs use. These
  two CronJobs do not call them. The IHV probes passed on December 22. We applied only the two
  CronJobs after `kubectl diff` showed only their image lines.

## 2026-12-21

- `ihv-mcp-restart` and `qdrant-restart` run failure runtime `c4ffff29`. It differs from
  `8636dbf2` only in the IHV failed-Job archive, which now gives a Job one more attempt after a
  transient error. The IHV probes passed on December 21. We applied only the two CronJobs at
  23:34 UTC, after `kubectl diff` showed only their image lines.
- `ihv-mcp-restart` and `qdrant-restart` run failure runtime `8636dbf2`, which waits for the
  stderr copy of the Bash wrapper before its alert. The IHV probes passed on December 21. We
  applied only the two CronJobs at 18:12 UTC, after `kubectl diff` showed only their image
  lines, so the MCP Deployment and the Qdrant StatefulSet kept their Pods.

## 2026-12-20

- The reference ingest coordinator and nightly writer end a stalled Pod 60 s before their Job
  deadline, so the IHV failed-Job archive keeps its log. The renderer sets the coordinator Pod
  deadline, and a test checks both. We patched the live CronJobs at 14:32 UTC.
- `k8s/qdrant.yaml` excludes `service-01.nrp.mghpcc.org`, which the IHV `core-services` profile
  added on December 19. The placement test failed without it. The live StatefulSet gets it when
  we approve a Qdrant restart.

## 2026-12-19

- IHV `dev/tools/lint_scope.py` now writes `.prettierignore`, `.markdownlint-cli2.jsonc`, and
  the Ruff `extend-exclude` block from `.gitignore` and `.gitattributes`, and `make lint` runs
  its check. The hand-kept `.prettierignore` and Ruff `exclude` list copied part of
  `.gitignore`. Ruff now uses its default list and `.gitignore`. Prettier reads only
  `.prettierignore`, so it agrees with the tracked-file list.
- `make lint` reads the files that git tracks, less files marked `ihv-lint-exclude`, as in IHV.
  Before, Prettier read the whole folder and failed on a file that a VS Code extension wrote
  under `.github/modernize/`, and fixed path lists left out shell scripts, Dockerfiles, and
  Markdown files in other folders. Probe files in `dev/` and `k8s/` now fail the check, and the
  same files pass when marked. `.gitignore` also lists `.github/modernize/`.
- Pin the `qdrant-restart` and `ihv-mcp-restart` senders to failure runtime `9d9ef59e`, with
  the IHV move of every failure-logging consumer. The runtime passed the rclone, Python, and
  digest probes on December 19. We applied only the two CronJobs at 22:11 UTC, after
  `kubectl diff` showed only their image lines, so the MCP Deployment and the Qdrant
  StatefulSet did not restart.

## 2026-12-17

- Pin the `qdrant-restart` and `ihv-mcp-restart` senders to failure runtime `0421e1c4`, with
  the IHV move of every failure-logging consumer on December 17. The runtime passed the wrapper
  and digest probes. Guarded patches moved both live CronJobs, so the Qdrant StatefulSet did
  not restart.

## 2026-12-15

- Give the `qdrant-restart` CronJob a separate MCP readiness wait of 7,200 seconds
  (`MCP_READY_TIMEOUT_SECONDS`), and stop its retries after both services are back at one
  replica. On December 15 each of the six attempts from 02:02 to 04:54 UTC timed out after 900
  seconds of waiting for MCP, and each retry stopped Qdrant and MCP again. MCP could not mount
  West CephFS during the stall from 02:00 to 06:08 UTC, and the last MCP Pod started at 06:08
  UTC. The repeated restarts also left Qdrant down for the Qdrant East snapshot at 03:43 UTC. A
  failure after the services return now ends with code 3, and a `podFailurePolicy` rule fails
  the Job at once, so the failure alert reports it without another restart cycle.
  `tests/test_mcp_runtime_resources.py` covers a slow MCP start and an MCP that never becomes
  ready.

## 2026-12-13

- Move the two MCP restart senders from the IHV failure runtime `498566eb` to `5774be45`, with
  every other IHV failure-logging consumer. `tests/test_failure_runtime_contracts.py` pins the
  new digest. The live CronJobs take it with the IHV move after 09:11 UTC on December 14.
- Remove the IHV `tests/` folder from the test path. IHV `a3a1f8b1` made `tests/dev` and
  `tests/k8s` regular packages, and they then hid the `dev` and `k8s` namespace packages of the
  IHV root. Pytest stopped before the first test, because it could not load
  `dev.checks.pytest_timeout_policy`. The `tests` package still finds the IHV test helpers.
- Add `ry-gpu-06.sdsc.optiputer.net` to the Qdrant host exclusions. IHV `c220de37` added the
  host to the `core-services` profile, and `tests/test_qdrant_placement.py` found the missing
  host after the repair above. The StatefulSet takes the exclusion at its next apply. NRP
  cordoned the host, and Qdrant runs on `k8s-gen4-05`.
- Move `IHV_REF` from `1271ef52` to IHV `a835deb5`, so that CI reads the registry with the new
  host. The 246 tests and the plans for all three images passed against a clean IHV checkout at
  that commit.
- Move the two MCP restart senders from the IHV failure runtime `322a63b4` to `498566eb`, with
  every other IHV failure-logging consumer. `tests/test_failure_runtime_contracts.py` pins the
  new digest. The live CronJobs take it with the IHV move.

## 2026-12-11

- Move `IHV_REF` from `55e584bc` (November 19) to IHV `1271ef52`. CI sources
  `k8s/runtime/kubectl_runtime.sh`, the image plan hashes `k8s/jobs/manifest_rendering.sh`, and
  `scripts/image_pipeline.py` imports the review pipeline from `k8s.images`. IHV moved these
  files out of `splat/scripts/` and `dev/images/`. The test suite and the plans for all three
  images passed against a clean IHV checkout at that commit.

- Document the local Codex connection to NRP Accounting MCP and how to use it for IHV resource
  accounting. The connection returned summaries for `ihv-cenic` and `nrp-thingsboard`.
  [Setup](README.md#nrp-accounting-in-codex)

- Move the two MCP restart senders to the IHV failure runtime `322a63b4`, with every other IHV
  failure-logging consumer. IHV qualified the runtime on December 10.
  `tests/test_failure_runtime_contracts.py` pins the new digest.

## 2026-12-04

- Keep Qdrant off the unstable West nodes in the IHV `core-services` node profile. Its node
  `ucm-fiona01.ucmerced.edu` restarted Qdrant three times on December 4, and the 03:43 UTC
  snapshot failed. Qdrant moved to `k8s-gen4-05.calit2.optiputer.net` at 05:12 UTC, and the API
  followed it at 05:18 UTC through its required Pod affinity. `ihv_chunks` stayed green with
  19,923 points. `tests/test_qdrant_placement.py` compares the list with the IHV registry.

## 2026-12-03

- Move the two MCP restart senders to the shared failure runtime `ad305d56` and its package
  paths. The Qdrant restart script now imports `k8s.runtime.k8s_service_account`, and the MCP
  restart runs `k8s/failure_logging/wrap_k8s_job_with_logging.sh`.

- Roll out the repository-layout MCP images. The reference coordinator now runs CPU image
  `c1a68997`, and the GPU writer CronJob and the API run `3828cfb4`. The API answered the same
  search and fetch requests with the same results before and after the change.

- Verify the first natural run of the CPU-first reference coordinator. At 12:00 UTC it read 777
  PDFs, found no changed input, chose `skip`, and left the suspended GPU writer Job unstarted.

- Let the MCP and Qdrant restart senders save Pod state when a restart fails. The
  `ihv-mcp-restart` Role adds reads of Deployments, ReplicaSets, Pods, Pod logs, and events.
  The `qdrant-restart` Role adds reads of ControllerRevisions and Pod logs. A test checks each
  capture read and keeps `patch` as the only write. Quiet probes on both live senders saved
  complete bundles with no Forbidden error.

- Build and qualify the MCP images with the repository layout. Pipeline 95784 built `mcp`,
  `mcp-gpu`, and `mcp-combined` from `6e33cb3`. A read-only Job on each image imported the
  preflight, coordinator, index, and server modules from `/app/src` and the shared modules from
  `/app/common`. The CPU and GPU images embedded text with 768 dimensions, and the combined
  image has its Qdrant binary and supervisor command. No live object uses the new images yet.

## 2026-12-02

- Use the repository layout in the MCP image context and in the images. The context root now
  holds the recipes, `src/`, `scripts/`, and `supervisord.conf`. Each image copies `src/` to
  `/app/src` and sets `PYTHONPATH=/app/src:/app`. Manifests and the coordinator renderer no
  longer set the package path. A Pod with the current CPU image imported the preflight,
  coordinator, and shared IHV modules without that setting. The builder rejects a recipe name
  outside the context root, such as `mcp/Dockerfile`. The export fails when an IHV dependency
  repeats an MCP path. Live images do not change until the next build and rollout.

- Gate the nightly GPU writer CronJob for the CPU-first coordinator. Each writer Job starts
  suspended, and the coordinator starts it only for an `index` action. With
  `concurrencyPolicy: Replace`, the next schedule removes a skipped Job.

## 2026-12-01

- Normalize file modes in the exported MCP image context. Regular files get mode `0644` and
  executable files get `0755`. A CI checkout with umask `0000` now gives the same context
  digest as a local checkout, and the image has no world-writable application files.

- Start the nightly GPU writer without Job creation rights. After the cutover, the writer
  CronJob creates suspended Jobs. The CPU coordinator starts the Job of the same schedule time
  only for an `index` action, and it records a `skip` action on the Job. Its Role can read and
  patch only the listed writer Job names for 400 days. A live probe Job confirmed that
  Kubernetes rejects image and service account changes and stale versions.

- Start image pipelines on `main` from the Run pipeline form or the pipeline API. A push still
  does not start a pipeline.

- Use the IHV project runner for image CI. It runs one CI job at a time for IHV and MCP.
  Pipeline 95584 published the CPU image `ihv-mcp@sha256:9020fd63`. With that image, the
  standalone reference preflight returned `skip` for all 777 PDFs.

## 2026-11-29

- Set Qdrant requests and limits to 800 millicores and 1,280 MiB. Stage the live change for the
  next coordinated Qdrant and MCP restart.

## 2026-11-27

- Render the suspended CPU-first reference schedule. Preserve the original GPU writer template
  and use the same writer Job through retries.

- Render a standalone CPU reference preflight from the nightly writer settings. Check the exact
  rclone paths, the indexing checkpoint, and the Qdrant collection before returning a skip
  decision.

- Add a CPU-only reference checkpoint check. Use the indexer's file discovery, chunking
  configuration, and skip rules to report which staged PDFs still need indexing.

## 2026-11-18

- Exclude the node with lost-GPU admission failures from reference ingestion. Preserve the
  image, source, checkpoint and daily schedule. The native retry verifies 777 documents with
  zero errors. Update shared node-policy and test-plugin imports to their current IHV paths.
  Four focused deployment checks pass.

## 2026-11-15

- Add the GitLab repository and private GitHub mirror. Keep both remotes aligned on `main`.
  Update the remaining CI blocker to project image-runner access. Preserve the later
  container-layout migration and current workloads.

## 2026-11-14

- Extract MCP into the sibling repository. Preserve filtered history, runtime source and local
  state. Own retrieval tests and image recipes here. Declare shared IHV source and native build
  dependencies. Keep runtime container paths and deployed workload specifications intact.
