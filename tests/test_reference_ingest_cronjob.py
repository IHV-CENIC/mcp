"""Regression coverage for nightly direct-S3 MCP reference ingestion."""

from __future__ import annotations

from pathlib import Path

import yaml

from k8s.nodes.cluster_node_exclusions import MANIFEST as NODE_MANIFEST
from k8s.nodes.cluster_node_exclusions import load_manifest


MANIFEST = Path("k8s/reference-ingest-cronjob.yaml")


def _documents() -> dict[str, dict[str, object]]:
    """Return manifest documents keyed by Kubernetes kind."""

    documents = [item for item in yaml.safe_load_all(MANIFEST.read_text()) if item]
    return {str(item["kind"]): item for item in documents}


def test_reference_filter_excludes_datasets_before_including_pdfs() -> None:
    """Prune the requested dataset tree while admitting PDFs at every depth."""

    config = _documents()["ConfigMap"]
    rules = str(config["data"]["filter.rules"]).splitlines()

    dataset_rule = "- /research-papers/_datasets/**"
    assert dataset_rule in rules
    assert "+ /*.[pP][dD][fF]" in rules
    assert "+ /**/*.[pP][dD][fF]" in rules
    assert rules.index(dataset_rule) < rules.index("+ /**/*.[pP][dD][fF]")
    for rule in ("- /.DS_Store", "- /**/.DS_Store", "- /._*", "- /**/._*"):
        assert rule in rules


def test_reference_cronjob_syncs_s3_then_runs_incremental_indexing() -> None:
    """Keep the nightly source, filter, schedule, and durable state contract explicit."""

    cronjob = _documents()["CronJob"]
    assert cronjob["metadata"]["namespace"] == "ihv-cenic"
    assert cronjob["spec"]["schedule"] == "0 4 * * *"
    assert cronjob["spec"]["timeZone"] == "America/Los_Angeles"
    # The coordinator starts each suspended writer Job. The next run replaces a skipped one.
    assert cronjob["spec"]["concurrencyPolicy"] == "Replace"
    assert cronjob["spec"]["jobTemplate"]["spec"]["suspend"] is True

    pod = cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    assert "hostAliases" not in pod
    assert pod["affinity"]["nodeAffinity"][
        "preferredDuringSchedulingIgnoredDuringExecution"
    ] == [
        {
            "weight": 100,
            "preference": {
                "matchExpressions": [
                    {
                        "key": "topology.kubernetes.io/region",
                        "operator": "In",
                        "values": ["us-west"],
                    }
                ]
            },
        }
    ]
    assert pod["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"][
        "nodeSelectorTerms"
    ][0]["matchExpressions"] == [
        {
            "key": "kubernetes.io/hostname",
            "operator": "NotIn",
            "values": load_manifest(NODE_MANIFEST)["profiles"]["reference-ingest"],
        }
    ]

    sync = pod["initContainers"][0]
    sync_command = sync["args"][0]
    assert '":s3:${S3_BUCKET}/${REFERENCE_S3_PREFIX}"' in sync_command
    assert "--filter-from /config/filter.rules" in sync_command
    assert "--delete-excluded" in sync_command
    assert "--fast-list" not in sync_command
    sync_env = {item["name"]: item for item in sync["env"]}
    assert sync_env["REFERENCE_S3_PREFIX"]["value"] == "IHV_UPLOAD/_reference"
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_ENDPOINT_URL"):
        assert sync_env[name]["valueFrom"]["secretKeyRef"]["name"] == "s3-readonly-credentials"

    indexer = pod["containers"][0]
    index_command = indexer["args"][0]
    assert "python -m ihv.index_papers" in index_command
    assert "--state /storage/data/reference_papers_state.json" in index_command
    assert "--force" not in index_command
    assert "@sha256:" in indexer["image"]
    index_env = {item["name"]: item["value"] for item in indexer["env"]}
    assert index_env["QDRANT_TIMEOUT_SECONDS"] == "60"


def test_reference_ingest_uses_shared_papers_and_durable_state_claims() -> None:
    """Preserve synchronized PDFs and incremental state across nightly Pods."""

    documents = _documents()
    state_claim = documents["PersistentVolumeClaim"]
    assert state_claim["metadata"]["name"] == "ihv-index-state"
    assert state_claim["spec"]["storageClassName"] == "rook-cephfs"
    assert state_claim["spec"]["accessModes"] == ["ReadWriteMany"]

    pod = documents["CronJob"]["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    volumes = {
        item["name"]: item["persistentVolumeClaim"]["claimName"]
        for item in pod["volumes"]
        if "persistentVolumeClaim" in item
    }
    assert volumes == {
        "ihv-papers": "ihv-papers",
        "ihv-data": "ihv-index-state",
    }


def test_reference_checkpoint_errors_fail_the_nightly_job(tmp_path: Path) -> None:
    """Run the deployed post-check against healthy, failed, and malformed state."""
    import json
    import subprocess
    import sys

    cronjob = _documents()["CronJob"]
    command = cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0][
        "args"
    ][0]
    postcheck = command.split("python - <<'PYTHON'\n", 1)[1].rsplit("PYTHON", 1)[0]
    checkpoint = tmp_path / "state.json"
    postcheck = postcheck.replace("/storage/data/reference_papers_state.json", str(checkpoint))
    for content, success in [
        (json.dumps({"docs": {"paper.pdf": {"chunks": 3}}}), True),
        (json.dumps({"docs": {"paper.pdf": {"error": "Qdrant conflict"}}}), False),
        ("\x00", False),
    ]:
        checkpoint.write_text(content)
        result = subprocess.run(
            [sys.executable, "-c", postcheck],
            capture_output=True,
            text=True,
            check=False,
        )
        assert (result.returncode == 0) == success
        if success:
            assert "1 documents, zero errors" in result.stdout
        elif "Qdrant conflict" in content:
            assert "1 document errors" in result.stderr
