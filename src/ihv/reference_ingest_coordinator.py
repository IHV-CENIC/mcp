"""Run the nightly CPU check and hand off to one Kubernetes GPU writer."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
import ssl
from time import sleep as pause
from typing import Any, Protocol
from urllib.parse import quote

from ihv.index_papers import build_paper_index_parser, build_paper_index_request
from ihv.reference_ingest_preflight import preflight


SLOT = "ihv-reference-ingest-gpu-writer"
_TEMPLATE = "ihv-cenic.org/reference-writer-template"
_SNAPSHOT_SECONDS = 900
_MIN_SLOT_RETENTION_SECONDS = 3600


class Batch(Protocol):
    """Read named Jobs and submit the original GPU writer."""

    def get(self, name: str) -> dict[str, Any] | None: ...

    def create(self, body: dict[str, Any]) -> dict[str, Any]: ...

    def delete(self, name: str, *, uid: str) -> None: ...


class KubernetesBatch:
    """Use the projected API token and cluster CA for the namespaced Job API."""

    def __init__(self, namespace: str, credentials: Path) -> None:
        self.path = f"/apis/batch/v1/namespaces/{quote(namespace, safe='')}/jobs"
        self.token = credentials / "token"
        self.context = ssl.create_default_context(cafile=str(credentials / "ca.crt"))

    def _request(
        self, method: str, suffix: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        token = self.token.read_text(encoding="utf-8").strip()
        connection = HTTPSConnection(
            "kubernetes.default.svc", timeout=10, context=self.context
        )
        try:
            connection.request(
                method,
                self.path + suffix,
                body=json.dumps(body).encode() if body is not None else None,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )
            response = connection.getresponse()
            if method == "GET" and response.status == 404:
                return None
            if response.status not in (200, 201, 202):
                raise OSError(f"Kubernetes Job {method} returned HTTP {response.status}.")
            result = json.loads(response.read())
            if not isinstance(result, dict):
                raise ValueError("Kubernetes returned an invalid Job object.")
            return result
        finally:
            connection.close()

    def get(self, name: str) -> dict[str, Any] | None:
        return self._request("GET", "/" + quote(name, safe=""))

    def create(self, body: dict[str, Any]) -> dict[str, Any]:
        result = self._request("POST", "", body)
        assert result is not None
        return result

    def delete(self, name: str, *, uid: str) -> None:
        self._request(
            "DELETE",
            "/" + quote(name, safe=""),
            {
                "apiVersion": "v1",
                "kind": "DeleteOptions",
                "propagationPolicy": "Background",
                "preconditions": {"uid": uid},
            },
        )


def _terminal(job: dict[str, Any]) -> str | None:
    states = {
        row["type"]
        for row in job.get("status", {}).get("conditions", [])
        if row["status"] == "True" and row["type"] in ("Complete", "Failed")
    }
    if len(states) > 1:
        raise ValueError("The GPU writer has conflicting terminal conditions.")
    return next(iter(states), None)


def _owner(job: dict[str, Any]) -> dict[str, Any] | None:
    return next(
        (
            reference
            for reference in job["metadata"].get("ownerReferences", [])
            if reference.get("controller") and reference["kind"] == "Job"
        ),
        None,
    )


def capture_slot(
    batch: Batch, *, now: datetime, owner_uid: str | None = None
) -> dict[str, str | bool | None]:
    """Record the writer slot before rclone reads the original claims."""
    writer = batch.get(SLOT)
    owner = _owner(writer) if writer is not None else None
    resume = owner is not None and owner["uid"] == owner_uid
    if writer is not None and not resume and _terminal(writer) is None:
        raise ValueError("Another scheduling attempt owns the active GPU writer.")
    return {
        "writer_uid": writer["metadata"]["uid"] if writer is not None else None,
        "captured_at": now.isoformat(),
        "resume": resume,
    }


def _contains(observed: Any, expected: Any) -> bool:
    """Compare submitted fields while allowing ordinary API defaults."""
    if isinstance(expected, dict):
        return isinstance(observed, dict) and all(
            key in observed and _contains(observed[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(observed, list)
            and len(observed) == len(expected)
            and all(
                _contains(value, requested)
                for value, requested in zip(observed, expected, strict=True)
            )
        )
    return bool(observed == expected)


def _verify_writer(
    writer: dict[str, Any],
    *,
    owner: dict[str, Any],
    template: dict[str, Any],
    digest: str,
) -> str:
    meta = writer["metadata"]
    spec = writer["spec"]
    if (
        meta["name"] != SLOT
        or _owner(writer) != owner
        or meta.get("annotations", {}).get(_TEMPLATE) != digest
        or spec.get("parallelism") != 1
        or spec.get("completions") != 1
        or spec.get("podReplacementPolicy") != "Failed"
        or not _contains(spec["template"], template)
    ):
        raise ValueError("The GPU writer does not match this scheduling attempt and template.")
    return str(meta["uid"])


def _release_previous_writer(
    batch: Batch,
    writer: dict[str, Any],
    *,
    end: datetime,
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
) -> None:
    """Clear only a terminal writer whose exact parent finished."""
    previous_owner = _owner(writer)
    if (
        previous_owner is None
        or _terminal(writer) is None
        or not writer["metadata"].get("annotations", {}).get(_TEMPLATE)
    ):
        raise ValueError("The retained GPU writer has no verified terminal owner.")
    previous_parent = batch.get(previous_owner["name"])
    if (
        previous_parent is None
        or previous_parent["metadata"]["uid"] != previous_owner["uid"]
        or _terminal(previous_parent) is None
    ):
        raise ValueError("The retained GPU writer's parent has not reached a terminal state.")

    uid = writer["metadata"]["uid"]
    batch.delete(SLOT, uid=uid)
    while now() < end:
        current = batch.get(SLOT)
        if current is None:
            return
        if current["metadata"]["uid"] != uid:
            raise ValueError("The GPU writer slot was taken by another scheduling attempt.")
        sleep(min(5, max(0, (end - now()).total_seconds())))
    raise TimeoutError(
        "The previous GPU writer did not clear before the source comparison expired."
    )


def coordinate(
    batch: Batch,
    *,
    parent_name: str,
    parent_uid: str,
    writer_spec: dict[str, Any],
    snapshot: dict[str, Any],
    decision: Callable[[], dict[str, str | int]],
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
) -> dict[str, str | int]:
    """Preserve the fixed writer slot through retries and report native completion."""
    parent = batch.get(parent_name)
    if parent is None or parent["metadata"]["uid"] != parent_uid:
        raise ValueError("The scheduled reference Job has a different identity.")
    end = datetime.fromisoformat(parent["status"]["startTime"]) + timedelta(
        seconds=parent["spec"]["activeDeadlineSeconds"]
    )
    owner = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "name": parent_name,
        "uid": parent_uid,
        "controller": True,
    }
    digest = sha256(json.dumps(writer_spec, sort_keys=True).encode()).hexdigest()
    writer = batch.get(SLOT)
    if writer is None or _owner(writer) != owner:
        # Keep the slot stable across both the dry run and the checkpoint/collection reads.
        action = decision()
        observed = batch.get(SLOT)
        if (
            writer != observed
            or snapshot["writer_uid"] != (writer["metadata"]["uid"] if writer else None)
            or (writer and _terminal(writer) is None)
        ):
            raise ValueError("The GPU writer slot changed during the CPU checks.")
        captured = datetime.fromisoformat(snapshot["captured_at"])
        source_expires = min(end, captured + timedelta(seconds=_SNAPSHOT_SECONDS))
        if not captured <= now() < source_expires:
            raise ValueError("The CPU source comparison or scheduling attempt has expired.")
        if action["action"] == "skip":
            return action
        if action["action"] != "index":
            raise ValueError("The CPU check returned an unsupported action.")
        if writer is not None:
            _release_previous_writer(batch, writer, end=source_expires, now=now, sleep=sleep)
            # The previous writer was terminal for the whole source comparison.
            # Refresh the local checkpoint and Qdrant decision after clearing the slot.
            action = decision()
            if batch.get(SLOT) is not None or now() >= source_expires:
                raise ValueError(
                    "The GPU writer slot changed or the CPU checks expired during handoff."
                )
            if action["action"] == "skip":
                return action
            if action["action"] != "index":
                raise ValueError("The CPU check returned an unsupported action.")

        spec = deepcopy(writer_spec)
        remaining = int((end - now()).total_seconds())
        if remaining < 1:
            raise TimeoutError("The scheduling attempt expired before GPU submission.")
        spec["activeDeadlineSeconds"] = min(remaining, spec["activeDeadlineSeconds"])
        # Keep completed children visible for the rest of their parent's retry window.
        spec["ttlSecondsAfterFinished"] = max(remaining, _MIN_SLOT_RETENTION_SECONDS)
        spec.update(parallelism=1, completions=1, podReplacementPolicy="Failed")
        body = {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": SLOT,
                "ownerReferences": [owner],
                "annotations": {_TEMPLATE: digest},
            },
            "spec": spec,
        }
        try:
            writer = batch.create(body)
        except OSError:
            writer = batch.get(SLOT)
            if writer is None:
                raise

    uid = _verify_writer(writer, owner=owner, template=writer_spec["template"], digest=digest)
    while now() < end:
        state = _terminal(writer)
        if state == "Complete":
            return {"action": "index", "writer_uid": uid}
        if state == "Failed":
            raise RuntimeError(f"The GPU reference writer failed. Job UID {uid}.")
        sleep(min(5, max(0, (end - now()).total_seconds())))
        writer = batch.get(SLOT)
        if (
            writer is None
            or _verify_writer(
                writer, owner=owner, template=writer_spec["template"], digest=digest
            )
            != uid
        ):
            raise ValueError("The active GPU writer changed or disappeared.")
    raise TimeoutError(
        f"The GPU reference writer exceeded the scheduling deadline. Job UID {uid}."
    )


def _now() -> datetime:
    return datetime.now(UTC)


def main(argv: Sequence[str] | None = None) -> int:
    """Capture the writer slot or complete one nightly attempt."""
    parser = build_paper_index_parser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--capture-slot", action="store_true")
    parser.add_argument("--sync-report", type=Path)
    parser.add_argument("--writer-spec", type=Path)
    args = parser.parse_args(argv)
    batch = KubernetesBatch(os.environ["POD_NAMESPACE"], Path("/var/run/reference-kube"))
    uid = os.environ["REFERENCE_PARENT_UID"]
    if args.capture_slot:
        snapshot = capture_slot(batch, now=_now(), owner_uid=uid)
        args.snapshot.write_text(json.dumps(snapshot), encoding="utf-8")
        if snapshot["resume"]:
            args.snapshot.with_suffix(".resume").touch()
        return 0
    if args.sync_report is None or args.writer_spec is None:
        parser.error(
            "The scheduled coordinator requires a sync report and GPU writer template."
        )
    request = build_paper_index_request(args)
    result = coordinate(
        batch,
        parent_name=os.environ["REFERENCE_PARENT_NAME"],
        parent_uid=uid,
        writer_spec=json.loads(args.writer_spec.read_bytes()),
        snapshot=json.loads(args.snapshot.read_bytes()),
        decision=lambda: preflight(request, sync_report=args.sync_report),
        now=_now,
        sleep=pause,
    )
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
