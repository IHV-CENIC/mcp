"""Keep Qdrant, and the MCP API that follows it, off the unstable West hosts."""

from __future__ import annotations

from pathlib import Path

import yaml

from k8s.nodes.cluster_node_exclusions import MANIFEST as NODE_MANIFEST
from k8s.nodes.cluster_node_exclusions import load_manifest


def _workload(path: str, kind: str, name: str) -> dict:
    """Return one workload document from a manifest."""

    documents = yaml.safe_load_all(Path(path).read_text())
    return next(
        item
        for item in documents
        if item and item["kind"] == kind and item["metadata"]["name"] == name
    )


def test_qdrant_avoids_the_core_service_exclusions() -> None:
    """Exclude every host in the shared core-services profile."""

    pod = _workload("k8s/qdrant.yaml", "StatefulSet", "qdrant")["spec"]["template"]["spec"]
    required = pod["affinity"]["nodeAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"
    ]
    assert required["nodeSelectorTerms"] == [
        {
            "matchExpressions": [
                {
                    "key": "kubernetes.io/hostname",
                    "operator": "NotIn",
                    "values": load_manifest(NODE_MANIFEST)["profiles"]["core-services"],
                }
            ]
        }
    ]


def test_mcp_api_follows_qdrant_to_its_host() -> None:
    """Place the API on the Qdrant host, so it inherits the Qdrant exclusions."""

    pod = _workload("k8s/mcp-gpu.yaml", "Deployment", "ihv-mcp")["spec"]["template"]["spec"]
    terms = pod["affinity"]["podAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
    assert terms == [
        {
            "labelSelector": {"matchLabels": {"app": "qdrant"}},
            "topologyKey": "kubernetes.io/hostname",
        }
    ]
