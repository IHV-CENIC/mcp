# Changelog

## 2026-11-15

- Add the GitLab repository and private GitHub mirror. Keep both remotes aligned on `main`.
  Update the remaining CI blocker to project image-runner access. Preserve the later
  container-layout migration and current workloads.

## 2026-11-14

- Extract MCP into the sibling repository. Preserve filtered history, runtime source and local
  state. Own retrieval tests and image recipes here. Declare shared IHV source and native build
  dependencies. Keep runtime container paths and deployed workload specifications intact.
