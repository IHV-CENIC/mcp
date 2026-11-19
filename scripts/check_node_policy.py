"""Check standalone reference ingestion against the paired IHV node registry."""

import os
from pathlib import Path

from k8s.nodes.cluster_node_exclusions import load_manifest, sync

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    """Retain the shared exclusions without keeping MCP manifests in core IHV."""
    ihv_root = Path(os.environ.get("IHV_DIR", ROOT.parent / "ihv")).resolve()
    registry = load_manifest(ihv_root / "k8s/config/cluster-node-exclusions.json")
    registry["targets"] = ["k8s/reference-ingest-cronjob.yaml"]
    changed = sync(registry, ROOT, write=False)
    for target in changed:
        print(target)
    return int(bool(changed))


if __name__ == "__main__":
    raise SystemExit(main())
