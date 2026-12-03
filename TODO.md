# MCP tasks

- [/] Run nightly reference source and checkpoint checks before requesting a GPU. Preserve the
  existing GPU indexing path for changed documents and the single-writer schedule. The CPU
  coordinator starts the suspended GPU writer Job of the same schedule time only for an `index`
  action. CPU image `43cfee30` passed both actions against test writer CronJobs. The writer
  CronJob now creates suspended Jobs with `concurrencyPolicy: Replace`, and the coordinator
  schedule is active. Next, verify the first natural run at 12:00 UTC on December 3.

- [x] Let the two MCP restart senders save Pod state when a restart fails. Both Roles now grant
      each read that the failure capture makes, and `patch` stays the only write. The Roles
      were applied at 08:48 UTC on December 3. A quiet failing probe on each sender saved its
      Pods, Pod logs, and rollout history with no Forbidden error.
      [Evidence](tmp/tasks/dev/mcp-restart-roles-1203/README.md)

- [/] Migrate the legacy container layout from `/app/mcp/src` and `mcp/` build-context paths to
  standalone MCP paths. Update Dockerfiles, import paths, supervisor settings, manifests,
  archive producers and tests together. Build and qualify replacement images, then perform a
  controlled rollout with rollback digests. Verify API access, indexing and Qdrant persistence.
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
  - [ ] After the 12:00 UTC coordinator run on December 3, re-render the coordinator with its
        current image first, using
        [the re-render script](tmp/layout-migration-1203/rerender_coordinator.py). The live
        object sets `PYTHONPATH=/app:/app/mcp/src`, and a new image fails under it. Server dry
        runs with the current image and with `c1a68997` matched the live spec except for that
        setting and the image. Then change the digests. The
        [live digests](tmp/layout-migration-1203/live-digests-0340.txt) are the rollback
        targets.

- [x] Qualify standalone image CI on the IHV project runner. Pipeline 95584 started from the
      pipeline API on `main` and published the CPU image. The job service account, native Job,
      registry digest, and review artifact checks passed.
