"""Keep the node exclusion lists of our MCP manifests equal to the IHV registry."""

from __future__ import annotations

from scripts.check_node_policy import ROOT, TARGETS, main


def test_each_marked_list_equals_its_ihv_profile() -> None:
    """``scripts/check_node_policy.py --write`` writes the lists after a registry change."""
    assert main([]) == 0


def test_the_check_covers_each_marked_manifest() -> None:
    """A new ``node-exclusions`` marker needs its manifest in the target list."""
    marked = sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "k8s").rglob("*.yaml")
        if "# node-exclusions:" in path.read_text()
    )
    assert marked == sorted(TARGETS)
