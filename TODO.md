# MCP tasks

Status markers: `[ ]` unstarted, `[/]` in progress, `[WAIT]` waiting (its `Wait:` sentence
names the trigger), `[SKIP]` blocked (its `Blocker:` sentence names the blocker), and `[x]`
done.

- [x] Connect local Codex to NRP Accounting MCP and document the IHV use cases. Read-only
      queries returned the latest accounting date and summaries for both project namespaces.
      [Setup](README.md#nrp-accounting-in-codex)

- [x] Run nightly reference source and checkpoint checks before requesting a GPU. The CPU
      coordinator starts the suspended GPU writer Job of the same schedule time only for an
      `index` action. CPU image `43cfee30` passed both actions against test writer CronJobs.
      The first natural run at 12:00 UTC on December 3 found no changed input, chose `skip`,
      and left the writer Job unstarted.

- [x] Let the two MCP restart senders save Pod state when a restart fails. Both Roles now grant
      each read that the failure capture makes, and `patch` stays the only write. The Roles
      were applied at 08:48 UTC on December 3. A quiet failing probe on each sender saved its
      Pods, Pod logs, and rollout history with no Forbidden error.
      [Evidence](tmp/tasks/dev/mcp-restart-roles-1203/README.md)

- [x] Apply `k8s/qdrant.yaml` and `k8s/reference-ingest-cronjob.yaml`.
      `scripts/check_node_policy.py` renders both lists from the IHV node classes. We applied
      both from `243f4be` at 00:27 UTC on December 23. Qdrant excludes the 36 `core-services`
      hosts, and the reference ingest CronJob 29. Qdrant was Ready again in 55 seconds on
      `nautilus-it-cpu13.fullerton.edu`, its old node, so the MCP API did not need a restart.
      An API search returned hits.
      [Apply](../ihv/tmp/tasks/k8s/alert-threads-1222/README.md#the-mcp-node-class-apply)

- [ ] Send the API key in `src/ihv/smoke_mcp_sse.py`. The live API requires a key on every
      route, so the script gets 401 on `/health`. Read `MCP_API_KEY` and `MCP_API_KEY_HEADER`
      as the server does, and keep the key out of the output.
      [Found](../ihv/tmp/tasks/k8s/alert-threads-1222/README.md#the-mcp-node-class-apply)

- [WAIT] Migrate the legacy container layout from `/app/mcp/src` and `mcp/` build-context paths
  to standalone MCP paths. Update Dockerfiles, import paths, supervisor settings, manifests,
  archive producers and tests together. Build and qualify replacement images, then perform a
  controlled rollout with rollback digests. Verify API access, indexing and Qdrant persistence.
  Wait: the first `index` action of the reference coordinator, as the last subtask describes.
  - [x] Move the context, recipes, builder, manifests, renderer, and tests to the repository
        layout. Images own `PYTHONPATH=/app/src:/app`, so current images also run under the new
        manifests.
  - [x] Build and qualify the three images. Pipeline 95784 built them from `6e33cb3`: `mcp`
        `c1a68997`, `mcp-gpu` `3828cfb4`, and `mcp-combined` `ef973af4`. On each image a
        read-only Job imported the IHV modules from `/app/src` and `common` from `/app/common`.
        The CPU and GPU images embedded text with 768 dimensions. The combined image has its
        Qdrant binary and supervisor command.
        [Results](tmp/layout-migration-1203/qualify-0440/results.json) and
        [combined image](tmp/layout-migration-1203/qualify-combined-0441/)
  - [x] Roll out the three images with rollback digests. On December 3 at 12:05 UTC, a
        re-render removed the old `PYTHONPATH` from the coordinator. Then the coordinator moved
        to `c1a68997`. The GPU writer CronJob moved to `3828cfb4` at 12:06 UTC. A Job pulled
        that 4.2 GB image on the Qdrant node, and the API moved to it at 12:25 UTC. The API was
        down for 27 seconds. Search and fetch gave the same results as before.
        [Rollout and rollback digests](tmp/layout-migration-1203/rollout-1203/README.md)
  - [WAIT] Verify the first GPU writer run on `3828cfb4` after an `index` action. The December
    4 coordinator run on `c1a68997` completed at 12:03 UTC, and the writer Job annotation
    records `skip`. The December 6 run completed at 12:03 UTC and also chose `skip`. A daily
    observer saves each coordinator run through December 11 and stops at the first `index`
    action. [Runs and observer](tmp/reference-natural-watch-1205/README.md) Wait: the first
    `index` action. The coordinator chooses it only after the source sync copies new PDFs, and
    a daily observer watches each run through December 11.

- [x] Qualify standalone image CI on the IHV project runner. Pipeline 95584 started from the
      pipeline API on `main` and published the CPU image. The job service account, native Job,
      registry digest, and review artifact checks passed.
