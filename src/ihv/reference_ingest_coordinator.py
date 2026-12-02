"""Start the suspended GPU writer Job for one nightly CPU preflight action.

After the cutover, the GPU writer CronJob creates each scheduled Job with ``suspend: true``, so
the Job has no Pod and requests no GPU. The coordinator runs on the same schedule after the CPU
preflight. Its own Job name gives the schedule time, and that time gives the writer Job name.
The coordinator records the preflight action on that writer Job. An ``index`` action also
clears ``suspend``. The coordinator never creates or deletes a Job.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
import re
import ssl
from time import sleep as pause
from typing import Any, Protocol
from urllib.parse import quote


ACTION_ANNOTATION = "ihv-cenic.org/reference-action"
TOKEN_DIR = Path("/var/run/reference-kube")
JOB_NAME_ENV = "REFERENCE_JOB_NAME"
NAMESPACE_ENV = "POD_NAMESPACE"
_SCHEDULED_AT = "batch.kubernetes.io/cronjob-scheduled-timestamp"
_CONTROLLER_LABELS = frozenset(
    {
        "batch.kubernetes.io/controller-uid",
        "batch.kubernetes.io/job-name",
        "controller-uid",
        "job-name",
    }
)
# The preflight module returns these actions. This module does not import it, because the
# coordinator container does not need the Qdrant client.
_ACTIONS = frozenset({"index", "skip"})
_POLL_SECONDS = 10
_WAIT_SECONDS = 1800


class Batch(Protocol):
    """Read named batch objects and patch named Jobs in one namespace."""

    def get(self, resource: str, name: str) -> dict[str, Any] | None: ...

    def patch_job(self, name: str, body: dict[str, Any]) -> dict[str, Any]: ...


class KubernetesBatch:
    """Use the projected API token and cluster CA for the namespaced batch API."""

    def __init__(self, namespace: str, credentials: Path) -> None:
        self.path = f"/apis/batch/v1/namespaces/{quote(namespace, safe='')}"
        self.token = credentials / "token"
        self.context = ssl.create_default_context(cafile=str(credentials / "ca.crt"))

    def _request(
        self, method: str, resource: str, name: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        headers = {"Authorization": f"Bearer {self.token.read_text(encoding='utf-8').strip()}"}
        if body is not None:
            headers["Content-Type"] = "application/merge-patch+json"
        connection = HTTPSConnection(
            "kubernetes.default.svc", timeout=10, context=self.context
        )
        try:
            connection.request(
                method,
                f"{self.path}/{resource}/{quote(name, safe='')}",
                body=json.dumps(body).encode() if body is not None else None,
                headers=headers,
            )
            response = connection.getresponse()
            if method == "GET" and response.status == 404:
                return None
            if response.status != 200:
                raise OSError(
                    f"Kubernetes {resource} {method} returned HTTP {response.status}."
                )
            result = json.loads(response.read())
            if not isinstance(result, dict):
                raise ValueError(f"Kubernetes returned an invalid {resource} object.")
            return result
        finally:
            connection.close()

    def get(self, resource: str, name: str) -> dict[str, Any] | None:
        return self._request("GET", resource, name)

    def patch_job(self, name: str, body: dict[str, Any]) -> dict[str, Any]:
        result = self._request("PATCH", "jobs", name, body)
        assert result is not None
        return result


def scheduled_job_name(cronjob: str, scheduled: datetime) -> str:
    """Return the name that the CronJob controller gives the Job for one schedule time."""
    return f"{cronjob}-{int(scheduled.timestamp()) // 60}"


def schedule_time(job_name: str) -> datetime:
    """Return the schedule time that the CronJob controller put in a Job name."""
    prefix, _, minutes = job_name.rpartition("-")
    if not prefix or not re.fullmatch(r"[1-9][0-9]{0,11}", minutes):
        raise ValueError(f"Job {job_name} has no CronJob schedule time in its name.")
    return datetime.fromtimestamp(int(minutes) * 60, UTC)


def _scheduled(job: dict[str, Any]) -> datetime:
    value = job["metadata"].get("annotations", {}).get(_SCHEDULED_AT)
    if value is None:
        raise ValueError(f"Job {job['metadata']['name']} has no CronJob schedule time.")
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        raise ValueError(f"Job {job['metadata']['name']} has a schedule time without a zone.")
    return moment


def _verify_suspended(job: dict[str, Any], cronjob: dict[str, Any]) -> None:
    """Accept only a never-started suspended Job that matches the current CronJob template."""
    expected = cronjob["spec"]["jobTemplate"]["spec"]
    spec = job["spec"]
    pod = spec["template"]
    expected_pod = expected["template"]
    metadata = pod.get("metadata", {})
    expected_metadata = expected_pod.get("metadata", {})
    labels = {
        key: value
        for key, value in metadata.get("labels", {}).items()
        if key not in _CONTROLLER_LABELS
    }
    if (
        spec.get("suspend") is not True
        or job.get("status", {}).get("startTime") is not None
        or any(
            spec.get(key) != value
            for key, value in expected.items()
            if key not in ("suspend", "template")
        )
        or pod["spec"] != expected_pod["spec"]
        or metadata.get("annotations") != expected_metadata.get("annotations")
        or labels != expected_metadata.get("labels", {})
    ):
        raise ValueError(
            f"{job['metadata']['name']} is not the suspended Job from the current "
            "writer CronJob template."
        )


def coordinate(
    batch: Batch,
    *,
    coordinator_job: str,
    writer_cronjob: str,
    preflight: dict[str, Any],
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
) -> dict[str, str | bool]:
    """Record the preflight action on the writer Job of this coordinator's schedule time."""
    action = preflight.get("action")
    if action not in _ACTIONS:
        raise ValueError("The CPU preflight returned an unsupported action.")
    scheduled = schedule_time(coordinator_job)
    name = scheduled_job_name(writer_cronjob, scheduled)
    end = now() + timedelta(seconds=_WAIT_SECONDS)
    while True:
        cronjob = batch.get("cronjobs", writer_cronjob)
        if (
            cronjob is None
            or cronjob["spec"]["jobTemplate"]["spec"].get("suspend") is not True
        ):
            raise ValueError(f"CronJob {writer_cronjob} does not create suspended Jobs.")
        job = batch.get("jobs", name)
        if job is not None:
            break
        remaining = (end - now()).total_seconds()
        if remaining <= 0:
            raise TimeoutError(f"CronJob {writer_cronjob} did not create {name} in time.")
        sleep(min(_POLL_SECONDS, remaining))

    owner = next(
        (ref for ref in job["metadata"].get("ownerReferences", []) if ref.get("controller")),
        None,
    )
    if (
        owner is None
        or owner["kind"] != "CronJob"
        or owner["uid"] != cronjob["metadata"]["uid"]
        or _scheduled(job) != scheduled
    ):
        raise ValueError(f"{name} is not the scheduled run of CronJob {writer_cronjob}.")
    result: dict[str, str | bool] = {"writer_job": name, "writer_uid": job["metadata"]["uid"]}
    recorded = job["metadata"].get("annotations", {}).get(ACTION_ANNOTATION)
    if recorded is not None:
        if recorded not in _ACTIONS:
            raise ValueError(f"{name} has an unsupported recorded action.")
        return {"action": recorded, **result, "applied": False}

    _verify_suspended(job, cronjob)
    # With the resource version, the API server rejects the patch if the Job changed.
    patch: dict[str, Any] = {
        "metadata": {
            "resourceVersion": job["metadata"]["resourceVersion"],
            "annotations": {ACTION_ANNOTATION: action},
        }
    }
    if action == "index":
        patch["spec"] = {"suspend": False}
    batch.patch_job(name, patch)
    return {"action": action, **result, "applied": True}


def _now() -> datetime:
    return datetime.now(UTC)


def main(argv: Sequence[str] | None = None) -> int:
    """Apply one nightly preflight action and print the writer result as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--action-file",
        type=Path,
        required=True,
        help="Action JSON from ihv.reference_ingest_preflight",
    )
    parser.add_argument(
        "--writer-cronjob", required=True, help="CronJob that creates the suspended writer Job"
    )
    args = parser.parse_args(argv)
    result = coordinate(
        KubernetesBatch(os.environ[NAMESPACE_ENV], TOKEN_DIR),
        coordinator_job=os.environ[JOB_NAME_ENV],
        writer_cronjob=args.writer_cronjob,
        preflight=json.loads(args.action_file.read_text(encoding="utf-8")),
        now=_now,
        sleep=pause,
    )
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
