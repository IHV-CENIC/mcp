# MCP tasks

- [ ] Migrate the legacy container layout from `/app/mcp/src` and `mcp/` build-context paths to
      standalone MCP paths. Update Dockerfiles, import paths, supervisor settings, manifests,
      archive producers and tests together. Build and qualify replacement images, then perform
      a controlled rollout with rollback digests. Verify API access, indexing and Qdrant
      persistence.

- [/] SKIP: Activate standalone image CI after the project gains access to the IHV image
  runner. GitLab and GitHub now host the repository. The image runner currently serves only
  IHV. Keep the prepared CI files inactive until maintainers assign and qualify runner access.
