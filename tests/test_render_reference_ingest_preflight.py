"""Keep the CPU-only Job aligned with the maintained reference writer."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from scripts.render_reference_ingest_preflight import (
    build_nightly_candidate,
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
    worker["env"][1]["value"] = "http://candidate-only"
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


def test_nightly_candidate_keeps_schedule_and_mounts_credentials_only_in_coordinator():
    """Keep the native GPU template intact and render the new schedule suspended."""
    cron = _cronjob()
    baseline = deepcopy(cron)
    bundle = build_nightly_candidate(
        cron,
        name="cpu-candidate",
        cpu_image=CPU_IMAGE,
        service_account="reference-job-launcher",
    )
    template, planned = bundle["items"]
    assert cron == baseline and planned["kind"] == "CronJob"
    assert planned["spec"]["suspend"] and planned["spec"]["concurrencyPolicy"] == "Forbid"
    for key in ("schedule", "timeZone", "startingDeadlineSeconds"):
        assert planned["spec"][key] == baseline["spec"][key]
    assert template["immutable"]
    assert planned["spec"]["jobTemplate"]["spec"]["podReplacementPolicy"] == "Failed"
    import json

    assert (
        json.loads(template["data"]["job-spec.json"])
        == baseline["spec"]["jobTemplate"]["spec"]
    )
    pod = planned["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    assert pod["serviceAccountName"] == "reference-job-launcher"
    assert pod["automountServiceAccountToken"] is False
    snapshot, sync, qdrant = pod["initContainers"]
    (worker,) = pod["containers"]
    assert "--capture-slot" in snapshot["args"] and "--writer-spec" in worker["args"]
    assert "slot.resume" in sync["args"][0] and "slot.resume" in qdrant["args"][0]
    assert all(
        (any(m["name"] == "kube-token" for m in container["volumeMounts"]) == expected)
        for container, expected in [
            (snapshot, True),
            (sync, False),
            (qdrant, False),
            (worker, True),
        ]
    )
    assert all(
        "nvidia.com/gpu" not in c["resources"]["requests"]
        for c in (snapshot, sync, qdrant, worker)
    )
