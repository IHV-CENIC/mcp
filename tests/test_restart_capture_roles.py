"""MCP restart senders can read what their failure capture collects."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
READ_VERBS = ("get", "list", "watch")
# The Bash capture describes the target and each Pod, waits on rollout status, and lists the
# ReplicaSets, Pods, Pod logs, and events. The Python collector reads the target, its
# ControllerRevisions, the Pods, and each Pod's logs.
SENDERS = {
    "k8s/mcp-gpu.yaml": {
        ("apps", "deployments", "get"),
        ("apps", "deployments", "list"),
        ("apps", "deployments", "watch"),
        ("apps", "replicasets", "list"),
        ("", "pods", "get"),
        ("", "pods", "list"),
        ("", "pods/log", "get"),
        ("", "events", "list"),
    },
    "k8s/qdrant.yaml": {
        ("apps", "statefulsets", "get"),
        ("apps", "statefulsets", "list"),
        ("apps", "controllerrevisions", "list"),
        ("", "pods", "get"),
        ("", "pods", "list"),
        ("", "pods/log", "get"),
    },
}


def _restart_role(manifest: str) -> dict:
    """Return the Role that the manifest's restart CronJob runs with."""
    documents = [
        document
        for document in yaml.safe_load_all((REPO_ROOT / manifest).read_text())
        if isinstance(document, dict)
    ]
    cronjob = next(document for document in documents if document["kind"] == "CronJob")
    account = cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"]["serviceAccountName"]
    return next(
        document
        for document in documents
        if document["kind"] == "Role" and document["metadata"]["name"] == account
    )


def _granted(role: dict) -> set[tuple[str, str, str]]:
    """Expand Role rules into (API group, resource, verb) grants."""
    return {
        (group, resource, verb)
        for rule in role["rules"]
        for group in rule["apiGroups"]
        for resource in rule["resources"]
        for verb in rule["verbs"]
    }


@pytest.mark.parametrize("manifest", sorted(SENDERS))
def test_restart_role_grants_every_capture_read(manifest: str) -> None:
    """A failed restart saves the workload's rollout history, Pods, and Pod logs."""
    assert SENDERS[manifest] - _granted(_restart_role(manifest)) == set()


@pytest.mark.parametrize("manifest", sorted(SENDERS))
def test_restart_role_writes_only_by_patching(manifest: str) -> None:
    """The capture reads add no write other than patch and no wildcard."""
    role = _restart_role(manifest)
    for rule in role["rules"]:
        assert "*" not in rule["apiGroups"] + rule["resources"] + rule["verbs"]
    assert {verb for _, _, verb in _granted(role) if verb not in READ_VERBS} == {"patch"}
