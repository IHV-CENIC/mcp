"""Render the CPU reference preflight and nightly coordinator from the writer CronJob."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, date, datetime, time, timedelta
import json
from pathlib import Path
import re
import shlex
from typing import Any
from zoneinfo import ZoneInfo

import yaml


_REPORT = "/run/reference-preflight/combined.txt"
_ACTION_FILE = "/run/reference-action/action.json"
_SOURCE_VOLUMES = {"ihv-papers", "ihv-data", "ingest-config"}
# The coordinator starts at most startingDeadlineSeconds late and then runs within this limit.
# With the writer deadline, a started writer ends before the next nightly schedule.
_COORDINATOR_DEADLINE_SECONDS = 3600
_ACCESS_DAYS = 400


def scheduled_job_name(cronjob: str, scheduled: datetime) -> str:
    """Return the name that the CronJob controller gives the Job for one schedule time."""
    return f"{cronjob}-{int(scheduled.timestamp()) // 60}"


def daily_schedule_times(cronjob: dict[str, Any], *, start: date, days: int) -> list[datetime]:
    """Return the UTC schedule times of a daily CronJob, in its own time zone."""
    if days < 1:
        raise ValueError("The Role needs at least one schedule day.")
    minute, hour, *rest = cronjob["spec"]["schedule"].split()
    if rest != ["*", "*", "*"] or not minute.isdigit() or not hour.isdigit():
        raise ValueError("The coordinator access supports only a daily schedule.")
    zone = ZoneInfo(cronjob["spec"].get("timeZone", "Etc/UTC"))
    times = []
    for offset in range(days):
        local = datetime.combine(start + timedelta(days=offset), time(int(hour), int(minute)))
        moment = local.replace(tzinfo=zone)
        # Reject a local time that a daylight saving change skips or repeats.
        if moment.astimezone(UTC).astimezone(zone).replace(tzinfo=None) != local or (
            moment.utcoffset() != local.replace(tzinfo=zone, fold=1).utcoffset()
        ):
            raise ValueError(
                "A daylight saving change skips or repeats the daily schedule time."
            )
        times.append(moment.astimezone(UTC))
    return times


def build_preflight_job(
    cronjob: dict[str, Any], *, name: str, cpu_image: str
) -> dict[str, Any]:
    """Bind a standalone read-only Job to the writer's actual source and index settings."""
    if not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", cpu_image):
        raise ValueError("The CPU image must use an immutable digest.")
    if cronjob["metadata"]["name"] != "ihv-reference-ingest-nightly":
        raise ValueError("Expected the maintained reference-ingest CronJob.")
    writer = deepcopy(cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"])
    sync = next(item for item in writer["initContainers"] if item["name"] == "sync-reference")
    (indexer,) = writer["containers"]
    header = "python -m ihv.index_papers "
    _, begins, content = indexer["args"][0].partition(header)
    command, ends, _ = content.partition("\npython - <<")
    if not begins or not ends:
        raise ValueError("The original reference index command is unrecognized.")
    index_args = shlex.split(command.replace("\\\n", ""))

    (sync_command,) = sync["args"]
    if not sync_command.endswith("--stats-one-line\n") or "\nrclone sync " not in sync_command:
        raise ValueError("The original reference sync command is unrecognized.")
    sync["args"] = [sync_command.rstrip() + f" \\\n  --dry-run --combined {_REPORT}\n"]
    report_mount = {"name": "report", "mountPath": str(Path(_REPORT).parent)}
    sync["volumeMounts"] = [{**mount, "readOnly": True} for mount in sync["volumeMounts"]] + [
        report_mount
    ]
    sync_resources = {"cpu": "1", "memory": "512Mi", "ephemeral-storage": "128Mi"}
    sync["resources"] = {"requests": sync_resources, "limits": dict(sync_resources)}

    volumes = []
    for volume in writer["volumes"]:
        if volume["name"] in _SOURCE_VOLUMES:
            if "persistentVolumeClaim" in volume:
                volume["persistentVolumeClaim"]["readOnly"] = True
            volumes.append(volume)
    volumes.append({"name": "report", "emptyDir": {"sizeLimit": "64Mi"}})
    worker_resources = {"cpu": "200m", "memory": "256Mi"}
    worker = {
        "name": "preflight",
        "image": cpu_image,
        "imagePullPolicy": "IfNotPresent",
        "command": ["python", "-m", "ihv.reference_ingest_preflight"],
        "args": [*index_args, "--sync-report", _REPORT],
        "env": [
            {"name": "PYTHONPATH", "value": "/app:/app/mcp/src"},
            *[entry for entry in indexer["env"] if entry["name"].startswith("QDRANT_")],
        ],
        "resources": {"requests": worker_resources, "limits": dict(worker_resources)},
        "volumeMounts": [
            {**mount, "readOnly": True}
            for mount in (*indexer["volumeMounts"], report_mount)
            if mount["name"] in {"ihv-papers", "ihv-data", "report"}
        ],
    }
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": cronjob["metadata"]["namespace"]},
        "spec": {
            "backoffLimit": 0,
            "activeDeadlineSeconds": 900,
            "ttlSecondsAfterFinished": 900,
            "template": {
                "metadata": {"labels": {"app": "ihv-reference-ingest-preflight"}},
                "spec": {
                    "restartPolicy": "Never",
                    "automountServiceAccountToken": False,
                    "nodeSelector": writer["nodeSelector"],
                    "affinity": writer["affinity"],
                    "imagePullSecrets": writer["imagePullSecrets"],
                    "initContainers": [sync],
                    "containers": [worker],
                    "volumes": volumes,
                },
            },
        },
    }


def build_nightly_coordinator(
    cronjob: dict[str, Any],
    *,
    name: str,
    cpu_image: str,
    service_account: str,
    target: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render a suspended CPU CronJob that decides whether the scheduled writer Job starts.

    The maintained writer CronJob supplies the source, checkpoint, and Qdrant settings. The
    target CronJob supplies the schedule and the writer Job names. It is the maintained writer
    unless a qualification run uses a test writer. Only the coordinator container gets the
    API token.
    """
    if not service_account or service_account == "default":
        raise ValueError("The nightly coordinator requires a dedicated service account.")
    target = cronjob if target is None else target
    pod = build_preflight_job(cronjob, name=name, cpu_image=cpu_image)["spec"]["template"][
        "spec"
    ]
    pod["serviceAccountName"] = service_account
    (sync,) = pod["initContainers"]
    (check,) = pod["containers"]
    action_dir = str(Path(_ACTION_FILE).parent)
    check["args"] += ["--output", _ACTION_FILE]
    check["volumeMounts"].append({"name": "action", "mountPath": action_dir})
    qdrant = deepcopy(
        next(
            item
            for item in cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"][
                "initContainers"
            ]
            if item["name"] == "ensure-qdrant-payload-indexes"
        )
    )
    pod_fields = {
        "POD_NAMESPACE": "metadata.namespace",
        "REFERENCE_JOB_NAME": "metadata.labels['batch.kubernetes.io/job-name']",
    }
    resources = {"cpu": "100m", "memory": "128Mi"}
    coordinator = {
        "name": "coordinate-reference",
        "image": cpu_image,
        "imagePullPolicy": "IfNotPresent",
        "command": ["python", "-m", "ihv.reference_ingest_coordinator"],
        "args": [
            "--action-file",
            _ACTION_FILE,
            "--writer-cronjob",
            target["metadata"]["name"],
        ],
        "env": [
            deepcopy(check["env"][0]),
            *(
                {"name": key, "valueFrom": {"fieldRef": {"fieldPath": field}}}
                for key, field in pod_fields.items()
            ),
        ],
        "resources": {"requests": resources, "limits": dict(resources)},
        "volumeMounts": [
            {"name": "action", "mountPath": action_dir, "readOnly": True},
            {"name": "kube-token", "mountPath": "/var/run/reference-kube", "readOnly": True},
        ],
    }
    pod["initContainers"] = [sync, qdrant, check]
    pod["containers"] = [coordinator]
    pod["volumes"] += [
        {"name": "action", "emptyDir": {"sizeLimit": "1Mi"}},
        {
            "name": "kube-token",
            "projected": {
                "sources": [
                    {"serviceAccountToken": {"path": "token", "expirationSeconds": 600}},
                    {
                        "configMap": {
                            "name": "kube-root-ca.crt",
                            "items": [{"key": "ca.crt", "path": "ca.crt"}],
                        }
                    },
                ]
            },
        },
    ]
    schedule = target["spec"]
    return {
        "apiVersion": "batch/v1",
        "kind": "CronJob",
        "metadata": {"name": name, "namespace": target["metadata"]["namespace"]},
        "spec": {
            "schedule": schedule["schedule"],
            "timeZone": schedule["timeZone"],
            "startingDeadlineSeconds": schedule["startingDeadlineSeconds"],
            "concurrencyPolicy": "Forbid",
            "suspend": True,
            "successfulJobsHistoryLimit": 3,
            "failedJobsHistoryLimit": 3,
            "jobTemplate": {
                "spec": {
                    "backoffLimit": 1,
                    "activeDeadlineSeconds": _COORDINATOR_DEADLINE_SECONDS,
                    "ttlSecondsAfterFinished": 86400,
                    "podReplacementPolicy": "Failed",
                    "template": {"metadata": {"labels": {"app": name}}, "spec": pod},
                }
            },
        },
    }


def build_coordinator_access(
    target: dict[str, Any],
    *,
    name: str,
    service_account: str,
    start: date,
    days: int = _ACCESS_DAYS,
) -> list[dict[str, Any]]:
    """Render a Role and RoleBinding for the named writer Jobs of each daily schedule time.

    Kubernetes cannot match a name pattern, so the Role lists each Job name. A coordinator
    run after the last listed day gets HTTP 403 and fails. Render the Role again before then.
    """
    times = daily_schedule_times(target, start=start, days=days)
    writer_cronjob = target["metadata"]["name"]
    metadata = {"name": name, "namespace": target["metadata"]["namespace"]}
    role = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {
            **metadata,
            "annotations": {"ihv-cenic.org/writer-jobs-until": times[-1].isoformat()},
        },
        "rules": [
            {
                "apiGroups": ["batch"],
                "resources": ["cronjobs"],
                "resourceNames": [writer_cronjob],
                "verbs": ["get"],
            },
            {
                "apiGroups": ["batch"],
                "resources": ["jobs"],
                "resourceNames": [
                    scheduled_job_name(writer_cronjob, moment) for moment in times
                ],
                "verbs": ["get", "patch"],
            },
        ],
    }
    binding = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "RoleBinding",
        "metadata": dict(metadata),
        "roleRef": {"apiGroup": "rbac.authorization.k8s.io", "kind": "Role", "name": name},
        "subjects": [
            {
                "kind": "ServiceAccount",
                "name": service_account,
                "namespace": metadata["namespace"],
            }
        ],
    }
    return [role, binding]


def _cronjob(path: Path) -> dict[str, Any]:
    docs = yaml.safe_load_all(path.read_text(encoding="utf-8"))
    (cronjob,) = (doc for doc in docs if doc and doc["kind"] == "CronJob")
    return cronjob


def main() -> int:
    """Print the rendered Kubernetes objects without contacting the cluster."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--writer", type=Path, default=Path("k8s/reference-ingest-cronjob.yaml")
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--cpu-image", required=True)
    parser.add_argument(
        "--nightly-service-account",
        help="Render the suspended nightly coordinator with its Role and RoleBinding.",
    )
    parser.add_argument(
        "--target-writer", type=Path, help="Test writer CronJob for a qualification run"
    )
    parser.add_argument(
        "--access-start",
        type=date.fromisoformat,
        default=datetime.now(UTC).date(),
        help="First schedule date in the Role (default: today in UTC)",
    )
    args = parser.parse_args()
    cronjob = _cronjob(args.writer)
    if not args.nightly_service_account:
        rendered = build_preflight_job(cronjob, name=args.name, cpu_image=args.cpu_image)
    else:
        target = _cronjob(args.target_writer) if args.target_writer else cronjob
        rendered = {
            "apiVersion": "v1",
            "kind": "List",
            "items": [
                *build_coordinator_access(
                    target,
                    name=args.name,
                    service_account=args.nightly_service_account,
                    start=args.access_start,
                ),
                build_nightly_coordinator(
                    cronjob,
                    name=args.name,
                    cpu_image=args.cpu_image,
                    service_account=args.nightly_service_account,
                    target=target,
                ),
            ],
        }
    print(json.dumps(rendered, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
