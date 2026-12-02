# MCP tasks

- [/] Run nightly reference source and checkpoint checks before requesting a GPU. Preserve the
  existing GPU indexing path for changed documents and the single-writer schedule. The
  standalone CPU preflight verifies the dry-run source comparison, checkpoint, and Qdrant. The
  suspended nightly candidate checks the GPU writer slot, repairs Qdrant keyword indexes on
  CPU, and waits for a writer only when indexing is needed. The CI CPU image returned `skip`
  for all 777 PDFs in the standalone preflight. Prepare an admission policy and binding that
  limit the `ihv-reference-job-launcher` account to the GPU writer. The platform owner must
  apply them. Then provision the account and exercise both paths with a CPU image that has
  normalized file modes. Do this before replacing the existing schedule.

- [ ] Migrate the legacy container layout from `/app/mcp/src` and `mcp/` build-context paths to
      standalone MCP paths. Update Dockerfiles, import paths, supervisor settings, manifests,
      archive producers and tests together. Build and qualify replacement images, then perform
      a controlled rollout with rollback digests. Verify API access, indexing and Qdrant
      persistence.

- [x] Qualify standalone image CI on the IHV project runner. Pipeline 95584 started from the
      pipeline API on `main` and published the CPU image. The job service account, native Job,
      registry digest, and review artifact checks passed.
