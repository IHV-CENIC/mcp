"""Render a standalone CPU preflight from the maintained reference CronJob."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import shlex
from typing import Any

import yaml


_REPORT = "/run/reference-preflight/combined.txt"
_SOURCE_VOLUMES = {"ihv-papers", "ihv-data", "ingest-config"}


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


def main() -> int:
    """Print the candidate Job as JSON without contacting Kubernetes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--writer", type=Path, default=Path("k8s/reference-ingest-cronjob.yaml")
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--cpu-image", required=True)
    args = parser.parse_args()
    docs = yaml.safe_load_all(args.writer.read_text(encoding="utf-8"))
    (cronjob,) = (doc for doc in docs if doc and doc["kind"] == "CronJob")
    print(
        json.dumps(
            build_preflight_job(cronjob, name=args.name, cpu_image=args.cpu_image), indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
