# MCP tasks

- [ ] Migrate the legacy container layout from `/app/mcp/src` and `mcp/` build-context paths to
      standalone MCP paths. Update Dockerfiles, import paths, supervisor settings, manifests,
      archive producers and tests together. Build and qualify replacement images, then perform
      a controlled rollout with rollback digests. Verify API access, indexing and Qdrant
      persistence.

- [/] SKIP: Activate standalone image CI after a remote and runner access exist. The checkout
  has no remote. The IHV project owns the current image runner. Keep the prepared CI files
  inactive until maintainers publish the source pin and assign runner access.
