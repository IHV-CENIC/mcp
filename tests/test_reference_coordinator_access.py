"""Limit the reference coordinator account to the named writer Jobs of its schedule."""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from ihv import reference_ingest_coordinator as coordinator
from scripts.render_reference_ingest_preflight import (
    build_coordinator_access,
    build_nightly_coordinator,
    scheduled_job_name,
)


ACCOUNT = "ihv-reference-ingest-coordinator"
CPU_IMAGE = "gitlab-registry.nrp-nautilus.io/ihv-cenic1/ihv/ihv-mcp@sha256:" + "8" * 64


def _documents(path: str) -> dict[str, dict[str, Any]]:
    documents = [doc for doc in yaml.safe_load_all(Path(path).read_text()) if doc]
    kinds = {doc["kind"]: doc for doc in documents}
    assert len(kinds) == len(documents)
    return kinds


def _writer_cronjob() -> dict[str, Any]:
    return _documents("k8s/reference-ingest-cronjob.yaml")["CronJob"]


def test_account_has_no_token_by_default() -> None:
    account = _documents("k8s/reference-coordinator-account.yaml")
    assert list(account) == ["ServiceAccount"]
    assert account["ServiceAccount"]["metadata"] == {"name": ACCOUNT, "namespace": "ihv-cenic"}
    assert account["ServiceAccount"]["automountServiceAccountToken"] is False


def test_role_names_each_scheduled_writer_job_and_grants_no_creation() -> None:
    """Read the writer CronJob, and read or patch only its named scheduled Jobs."""
    writer = _writer_cronjob()
    role, binding = build_coordinator_access(
        writer, name=ACCOUNT, service_account=ACCOUNT, start=date(2026, 12, 1), days=2
    )
    assert role["metadata"]["name"] == ACCOUNT and role["metadata"]["namespace"] == "ihv-cenic"
    # The first name is the live December 1 writer Job.
    jobs = ["ihv-reference-ingest-nightly-29935440", "ihv-reference-ingest-nightly-29936880"]
    assert role["rules"] == [
        {
            "apiGroups": ["batch"],
            "resources": ["cronjobs"],
            "resourceNames": ["ihv-reference-ingest-nightly"],
            "verbs": ["get"],
        },
        {
            "apiGroups": ["batch"],
            "resources": ["jobs"],
            "resourceNames": jobs,
            "verbs": ["get", "patch"],
        },
    ]
    assert role["metadata"]["annotations"] == {
        "ihv-cenic.org/writer-jobs-until": "2026-12-02T12:00:00+00:00"
    }
    assert binding["kind"] == "RoleBinding" and binding["metadata"] == {
        "name": ACCOUNT,
        "namespace": "ihv-cenic",
    }
    assert binding["roleRef"] == {
        "apiGroup": "rbac.authorization.k8s.io",
        "kind": "Role",
        "name": ACCOUNT,
    }
    assert binding["subjects"] == [
        {"kind": "ServiceAccount", "name": ACCOUNT, "namespace": "ihv-cenic"}
    ]


def test_role_follows_the_writer_time_zone_through_daylight_saving_time() -> None:
    """04:00 Pacific is 12:00 UTC on March 13, 2027 and 11:00 UTC from March 14."""
    role, _ = build_coordinator_access(
        _writer_cronjob(),
        name=ACCOUNT,
        service_account=ACCOUNT,
        start=date(2027, 3, 13),
        days=3,
    )
    assert role["rules"][1]["resourceNames"] == [
        "ihv-reference-ingest-nightly-30082320",
        "ihv-reference-ingest-nightly-30083700",
        "ihv-reference-ingest-nightly-30085140",
    ]


def test_role_rejects_a_schedule_that_is_not_daily_or_an_empty_window() -> None:
    writer = _writer_cronjob()
    options = {"name": ACCOUNT, "service_account": ACCOUNT, "start": date(2026, 12, 1)}
    with pytest.raises(ValueError, match="at least one"):
        build_coordinator_access(writer, days=0, **options)
    writer["spec"]["schedule"] = "0 4 * * 1"
    with pytest.raises(ValueError, match="daily"):
        build_coordinator_access(writer, days=1, **options)


def test_a_gated_writer_manifest_renders_the_same_access_and_coordinator() -> None:
    """The writer gate fields do not change the rendered access or coordinator."""
    gated = _writer_cronjob()
    assert gated["spec"]["jobTemplate"]["spec"]["suspend"] is True
    writer = deepcopy(gated)
    writer["spec"]["concurrencyPolicy"] = "Forbid"
    del writer["spec"]["jobTemplate"]["spec"]["suspend"]
    access = {
        "name": ACCOUNT,
        "service_account": ACCOUNT,
        "start": date(2026, 12, 1),
        "days": 3,
    }
    assert build_coordinator_access(gated, **access) == build_coordinator_access(
        writer, **access
    )
    render = {"name": ACCOUNT, "cpu_image": CPU_IMAGE, "service_account": ACCOUNT}
    assert build_nightly_coordinator(gated, **render) == build_nightly_coordinator(
        writer, **render
    )


def test_renderer_and_coordinator_agree_on_names_and_mounts() -> None:
    """The rendered Pod gives the coordinator the Job name, namespace, and token it reads."""
    moment = datetime(2026, 12, 2, 12, tzinfo=UTC)
    assert scheduled_job_name("x", moment) == coordinator.scheduled_job_name("x", moment)
    planned = build_nightly_coordinator(
        _writer_cronjob(), name=ACCOUNT, cpu_image=CPU_IMAGE, service_account=ACCOUNT
    )
    pod = planned["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    (container,) = pod["containers"]
    fields = {
        item["name"]: item["valueFrom"]["fieldRef"]["fieldPath"]
        for item in container["env"]
        if "valueFrom" in item
    }
    assert fields == {
        coordinator.NAMESPACE_ENV: "metadata.namespace",
        coordinator.JOB_NAME_ENV: "metadata.labels['batch.kubernetes.io/job-name']",
    }
    (mount,) = (item for item in container["volumeMounts"] if item["name"] == "kube-token")
    assert mount["mountPath"] == str(coordinator.TOKEN_DIR)
    assert pod["serviceAccountName"] == ACCOUNT


def test_a_started_writer_ends_before_the_next_schedule_replaces_its_job() -> None:
    """The latest coordinator end plus the writer deadline stays inside one day."""
    writer = _writer_cronjob()
    assert writer["spec"]["schedule"].split()[2:] == ["*", "*", "*"]
    planned = build_nightly_coordinator(
        writer, name=ACCOUNT, cpu_image=CPU_IMAGE, service_account=ACCOUNT
    )
    latest_end = (
        planned["spec"]["startingDeadlineSeconds"]
        + planned["spec"]["jobTemplate"]["spec"]["activeDeadlineSeconds"]
    )
    assert latest_end + writer["spec"]["jobTemplate"]["spec"]["activeDeadlineSeconds"] < 86400
