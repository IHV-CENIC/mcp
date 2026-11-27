# MCP tasks

- [/] Run nightly reference source and checkpoint checks before requesting a GPU. Preserve the
  existing GPU indexing path for changed documents and the single-writer schedule. The
  standalone CPU preflight verifies the dry-run source comparison, checkpoint, and Qdrant. The
  suspended nightly candidate checks the GPU writer slot, repairs Qdrant keyword indexes on
  CPU, and waits for a writer only when indexing is needed. Qualify the pinned CPU image,
  provision its launcher account, and exercise both paths in the cluster before replacing the
  existing schedule.

- [ ] Migrate the legacy container layout from `/app/mcp/src` and `mcp/` build-context paths to
      standalone MCP paths. Update Dockerfiles, import paths, supervisor settings, manifests,
      archive producers and tests together. Build and qualify replacement images, then perform
      a controlled rollout with rollback digests. Verify API access, indexing and Qdrant
      persistence.

- [/] SKIP: Activate standalone image CI after the project gains access to the IHV image
  runner. GitLab and GitHub now host the repository. The image runner currently serves only
  IHV. Keep the prepared CI files inactive until maintainers assign and qualify runner access.
