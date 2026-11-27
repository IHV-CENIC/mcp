"""Render a standalone CPU preflight from the maintained reference CronJob."""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
from typing import Any

import yaml


_REPORT = "/run/reference-preflight/combined.txt"
_SNAPSHOT = "/run/reference-preflight/slot.json"
_GPU_SPEC = "/run/reference-writer/job-spec.json"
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


def build_nightly_candidate(
    cronjob: dict[str, Any], *, name: str, cpu_image: str, service_account: str
) -> dict[str, Any]:
    """Render a suspended CPU coordinator with the existing GPU Job template."""
    if not service_account or service_account == "default":
        raise ValueError(
            "The nightly candidate requires a dedicated Job launcher service account."
        )
    original = deepcopy(cronjob["spec"])
    original_job = original["jobTemplate"]["spec"]
    writer_json = json.dumps(original_job, sort_keys=True)
    digest = sha256(writer_json.encode()).hexdigest()
    template_name = f"ihv-reference-writer-{digest[:16]}"
    namespace = cronjob["metadata"]["namespace"]
    pod = build_preflight_job(cronjob, name=name, cpu_image=cpu_image)["spec"]["template"][
        "spec"
    ]
    pod["serviceAccountName"] = service_account

    (worker,) = pod["containers"]
    worker["name"] = "coordinate-reference"
    worker["command"][-1] = "ihv.reference_ingest_coordinator"
    worker["args"] += ["--snapshot", _SNAPSHOT, "--writer-spec", _GPU_SPEC]
    owner_fields = {
        "POD_NAMESPACE": "metadata.namespace",
        "REFERENCE_PARENT_NAME": "metadata.labels['batch.kubernetes.io/job-name']",
        "REFERENCE_PARENT_UID": "metadata.labels['batch.kubernetes.io/controller-uid']",
    }
    owner_env = [
        {"name": key, "valueFrom": {"fieldRef": {"fieldPath": field}}}
        for key, field in owner_fields.items()
    ]
    worker["env"] += owner_env
    kube_mount = {
        "name": "kube-token",
        "mountPath": "/var/run/reference-kube",
        "readOnly": True,
    }
    worker["volumeMounts"] += [
        kube_mount,
        {
            "name": "writer-template",
            "mountPath": str(Path(_GPU_SPEC).parent),
            "readOnly": True,
        },
    ]
    capture = {
        "name": "capture-writer-slot",
        "image": cpu_image,
        "imagePullPolicy": "IfNotPresent",
        "command": list(worker["command"]),
        "args": ["--capture-slot", "--snapshot", _SNAPSHOT],
        "resources": deepcopy(worker["resources"]),
        "env": [deepcopy(worker["env"][0]), *deepcopy(owner_env)],
        "volumeMounts": [
            dict(kube_mount),
            {"name": "report", "mountPath": str(Path(_REPORT).parent)},
        ],
    }
    (sync,) = pod["initContainers"]
    qdrant = deepcopy(
        next(
            item
            for item in original_job["template"]["spec"]["initContainers"]
            if item["name"] == "ensure-qdrant-payload-indexes"
        )
    )
    restart = f"if [ -f {Path(_SNAPSHOT).with_suffix('.resume')} ]; then exit 0; fi\n"
    for container in (sync, qdrant):
        (command,) = container["args"]
        container["args"] = [restart + command]
    qdrant["volumeMounts"] = [
        {"name": "report", "mountPath": str(Path(_REPORT).parent), "readOnly": True}
    ]
    pod["initContainers"] = [capture, sync, qdrant]
    pod["volumes"] += [
        {"name": "writer-template", "configMap": {"name": template_name}},
        {
            "name": "kube-token",
            "projected": {
                "sources": [
                    {"serviceAccountToken": {"path": "token", "expirationSeconds": 3600}},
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
    original["suspend"] = True
    original_job["podReplacementPolicy"] = "Failed"
    original_job["template"]["spec"] = pod
    return {
        "apiVersion": "v1",
        "kind": "List",
        "items": [
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {"name": template_name, "namespace": namespace},
                "immutable": True,
                "data": {"job-spec.json": writer_json},
            },
            {
                "apiVersion": "batch/v1",
                "kind": "CronJob",
                "metadata": {"name": name, "namespace": namespace},
                "spec": original,
            },
        ],
    }


def main() -> int:
    """Print candidate Kubernetes objects without contacting the cluster."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--writer", type=Path, default=Path("k8s/reference-ingest-cronjob.yaml")
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--cpu-image", required=True)
    parser.add_argument(
        "--nightly-service-account", help="Render a suspended nightly candidate."
    )
    args = parser.parse_args()
    docs = yaml.safe_load_all(args.writer.read_text(encoding="utf-8"))
    (cronjob,) = (doc for doc in docs if doc and doc["kind"] == "CronJob")
    candidate = (
        build_nightly_candidate(
            cronjob,
            name=args.name,
            cpu_image=args.cpu_image,
            service_account=args.nightly_service_account,
        )
        if args.nightly_service_account
        else build_preflight_job(cronjob, name=args.name, cpu_image=args.cpu_image)
    )
    print(json.dumps(candidate, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
