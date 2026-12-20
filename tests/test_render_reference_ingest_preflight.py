"""Keep the CPU-only Job aligned with the maintained reference writer."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from scripts.render_reference_ingest_preflight import (
    build_nightly_coordinator,
    build_preflight_job,
)


CPU_IMAGE = "gitlab-registry.nrp-nautilus.io/ihv-cenic1/ihv/ihv-mcp@sha256:" + "8" * 64


def _cronjob():
    documents = yaml.safe_load_all(Path("k8s/reference-ingest-cronjob.yaml").read_text())
    return next(doc for doc in documents if doc["kind"] == "CronJob")


def test_preflight_job_reuses_original_source_policy_and_index_settings() -> None:
    """Keep the sync read-only and preserve the current writer unchanged."""
    cron = _cronjob()
    original = deepcopy(cron)
    candidate = build_preflight_job(cron, name="reference-preflight", cpu_image=CPU_IMAGE)
    assert cron == original
    assert candidate["kind"] == "Job" and candidate["metadata"]["namespace"] == "ihv-cenic"
    pod = candidate["spec"]["template"]["spec"]
    assert pod["automountServiceAccountToken"] is False
    (sync,) = pod["initContainers"]
    assert "--dry-run" in sync["args"][0] and "--combined" in sync["args"][0]
    assert "--filter-from /config/filter.rules" in sync["args"][0]
    assert "--checksum" in sync["args"][0] and "S3_BUCKET" in sync["args"][0]
    assert all(m["readOnly"] for m in sync["volumeMounts"] if m["name"] != "report")
    (worker,) = pod["containers"]
    assert worker["image"] == CPU_IMAGE
    assert worker["command"] == ["python", "-m", "ihv.reference_ingest_preflight"]
    assert "--parent-target-tokens" in worker["args"] and "1200" in worker["args"]
    assert (
        "--state" in worker["args"]
        and "/storage/data/reference_papers_state.json" in worker["args"]
    )
    assert all(m["readOnly"] for m in worker["volumeMounts"])
    assert all("nvidia.com/gpu" not in c["resources"]["requests"] for c in (sync, worker))
    assert all(
        v["persistentVolumeClaim"]["readOnly"]
        for v in pod["volumes"]
        if "persistentVolumeClaim" in v
    )
    assert (
        pod["affinity"]
        == original["spec"]["jobTemplate"]["spec"]["template"]["spec"]["affinity"]
    )
    pod["affinity"]["nodeAffinity"].clear()
    pod["nodeSelector"]["kubernetes.io/arch"] = "arm64"
    pod["imagePullSecrets"][0]["name"] = "candidate-only"
    next(e for e in worker["env"] if e["name"] == "QDRANT_URL")["value"] = (
        "http://candidate-only"
    )
    assert cron == original


def test_preflight_job_rejects_mutable_image_and_unrecognized_writer() -> None:
    """Fail closed if the digest or source command cannot be bound."""
    cron = _cronjob()
    with pytest.raises(ValueError, match="digest"):
        build_preflight_job(cron, name="probe", cpu_image="example/mcp:latest")
    pod = cron["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    pod["containers"][0]["args"][0] = "python arbitrary.py"
    with pytest.raises(ValueError, match="index command"):
        build_preflight_job(cron, name="probe", cpu_image=CPU_IMAGE)


def test_nightly_coordinator_shares_the_writer_schedule_and_isolates_the_api_token():
    """Decide on CPU first, then give the API token only to the coordinator container."""
    cron = _cronjob()
    baseline = deepcopy(cron)
    planned = build_nightly_coordinator(
        cron,
        name="reference-coordinator",
        cpu_image=CPU_IMAGE,
        service_account="reference-coordinator",
    )
    assert cron == baseline and planned["kind"] == "CronJob"
    assert planned["metadata"] == {"name": "reference-coordinator", "namespace": "ihv-cenic"}
    assert planned["spec"]["suspend"] and planned["spec"]["concurrencyPolicy"] == "Forbid"
    for key in ("schedule", "timeZone", "startingDeadlineSeconds"):
        assert planned["spec"][key] == baseline["spec"][key]
    job = planned["spec"]["jobTemplate"]["spec"]
    assert job["activeDeadlineSeconds"] == 3600 and job["podReplacementPolicy"] == "Failed"
    assert job["template"]["metadata"]["labels"] == {"app": "reference-coordinator"}
    pod = job["template"]["spec"]
    # A stalled Pod ends 60 s before each Job deadline, so the archive keeps its log.
    assert pod["activeDeadlineSeconds"] == job["activeDeadlineSeconds"] - 60
    writer = baseline["spec"]["jobTemplate"]["spec"]
    assert (
        writer["template"]["spec"]["activeDeadlineSeconds"]
        == writer["activeDeadlineSeconds"] - 60
    )
    assert pod["serviceAccountName"] == "reference-coordinator"
    assert pod["automountServiceAccountToken"] is False
    sync, qdrant, check = pod["initContainers"]
    (coordinator,) = pod["containers"]
    writer_pod = baseline["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    assert qdrant == next(
        item
        for item in writer_pod["initContainers"]
        if item["name"] == "ensure-qdrant-payload-indexes"
    )
    action_file = "/run/reference-action/action.json"
    assert check["command"] == ["python", "-m", "ihv.reference_ingest_preflight"]
    assert check["args"][-2:] == ["--output", action_file]
    assert coordinator["command"] == ["python", "-m", "ihv.reference_ingest_coordinator"]
    assert coordinator["args"] == [
        "--action-file",
        action_file,
        "--writer-cronjob",
        "ihv-reference-ingest-nightly",
    ]
    containers = (sync, qdrant, check, coordinator)
    mounts = {
        c["name"]: {m["name"]: m.get("readOnly", False) for m in c.get("volumeMounts", [])}
        for c in containers
    }
    assert [name for name, used in mounts.items() if "kube-token" in used] == [
        "coordinate-reference"
    ]
    assert mounts["preflight"]["action"] is False
    assert mounts["coordinate-reference"] == {"action": True, "kube-token": True}
    (token,) = (v for v in pod["volumes"] if v["name"] == "kube-token")
    assert token["projected"]["sources"][0] == {
        "serviceAccountToken": {"path": "token", "expirationSeconds": 600}
    }
    assert all("nvidia.com/gpu" not in c["resources"]["requests"] for c in containers)
    # The CPU image owns its package path, so no rendered container overrides it.
    assert not [
        c["name"]
        for c in containers
        if any(e["name"] == "PYTHONPATH" for e in c.get("env", []))
    ]
    with pytest.raises(ValueError, match="dedicated"):
        build_nightly_coordinator(
            cron, name="probe", cpu_image=CPU_IMAGE, service_account="default"
        )


def test_qualification_coordinator_checks_the_source_and_targets_a_test_writer():
    """A test writer supplies the schedule and Job names. The source settings stay the same."""
    cron = _cronjob()
    target = deepcopy(cron)
    target["metadata"]["name"] = "ihv-reference-gate-check"
    target["spec"].update(
        schedule="37 8 * * *", timeZone="Etc/UTC", startingDeadlineSeconds=600
    )
    planned = build_nightly_coordinator(
        cron,
        name="reference-coordinator-check",
        cpu_image=CPU_IMAGE,
        service_account="reference-coordinator",
        target=target,
    )
    assert (planned["spec"]["schedule"], planned["spec"]["timeZone"]) == (
        "37 8 * * *",
        "Etc/UTC",
    )
    assert planned["spec"]["startingDeadlineSeconds"] == 600
    pod = planned["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    assert pod["containers"][0]["args"][-1] == "ihv-reference-gate-check"
    production = build_nightly_coordinator(
        cron,
        name="reference-coordinator-check",
        cpu_image=CPU_IMAGE,
        service_account="reference-coordinator",
    )["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    assert pod["initContainers"] == production["initContainers"]
