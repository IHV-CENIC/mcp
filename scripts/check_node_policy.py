"""Keep the node exclusion lists of our MCP manifests equal to the paired IHV registry.

Each list carries a ``# node-exclusions: PROFILE`` marker. The IHV checkout owns the
registry and checks it with its own lint, so this script renders only the MCP targets. It
exits 1 and prints each target whose list differs. With ``--write`` it writes the lists.
"""

import argparse
import os
from pathlib import Path

from k8s.nodes.cluster_node_exclusions import load_manifest, sync

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["k8s/mcp-gpu.yaml", "k8s/qdrant.yaml", "k8s/reference-ingest-cronjob.yaml"]


def main(argv: list[str] | None = None) -> int:
    """Check or write the MCP lists from the profiles of the IHV registry."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="Write the lists")
    args = parser.parse_args(argv)
    ihv_root = Path(os.environ.get("IHV_DIR", ROOT.parent / "ihv")).resolve()
    registry = load_manifest(ihv_root / "k8s/config/cluster-node-exclusions.json")
    # Without the classes, sync renders the targets and leaves the IHV registry alone.
    targets = {"profiles": registry["profiles"], "targets": TARGETS}
    changed = sync(targets, ROOT, write=args.write)
    for target in changed:
        print(target)
    return int(bool(changed) and not args.write)


if __name__ == "__main__":
    raise SystemExit(main())
