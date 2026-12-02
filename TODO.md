# MCP tasks

- [/] Run nightly reference source and checkpoint checks before requesting a GPU. Preserve the
  existing GPU indexing path for changed documents and the single-writer schedule. The CPU
  coordinator starts the suspended GPU writer Job of the same schedule time only for an `index`
  action. CPU image `43cfee30` passed both actions against test writer CronJobs. The writer
  CronJob now creates suspended Jobs with `concurrencyPolicy: Replace`, and the coordinator
  schedule is active. Next, verify the first natural run at 12:00 UTC on December 3.

- [ ] Migrate the legacy container layout from `/app/mcp/src` and `mcp/` build-context paths to
      standalone MCP paths. Update Dockerfiles, import paths, supervisor settings, manifests,
      archive producers and tests together. Build and qualify replacement images, then perform
      a controlled rollout with rollback digests. Verify API access, indexing and Qdrant
      persistence.

- [x] Qualify standalone image CI on the IHV project runner. Pipeline 95584 started from the
      pipeline API on `main` and published the CPU image. The job service account, native Job,
      registry digest, and review artifact checks passed.
