"""Start the scheduled GPU writer Job only from a verified CPU preflight action."""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime, timedelta
import json

import pytest

from ihv import reference_ingest_coordinator
from ihv.reference_ingest_coordinator import (
    ACTION_ANNOTATION,
    KubernetesBatch,
    coordinate,
    schedule_time,
    scheduled_job_name,
)


SCHEDULED_AT = "batch.kubernetes.io/cronjob-scheduled-timestamp"
WRITER_CRONJOB = "ihv-reference-ingest-nightly"
SCHEDULED = datetime(2026, 12, 2, 12, tzinfo=UTC)
WRITER_JOB = f"{WRITER_CRONJOB}-29936880"
COORDINATOR_JOB = "ihv-reference-ingest-coordinator-29936880"
NOW = SCHEDULED + timedelta(minutes=4)
TEMPLATE = {
    "metadata": {"labels": {"app": "ihv-reference-ingest"}},
    "spec": {
        "restartPolicy": "Never",
        "containers": [{"name": "index-papers", "image": "immutable"}],
    },
}
CRONJOB = {
    "metadata": {"name": WRITER_CRONJOB, "uid": "cron-uid"},
    "spec": {
        "jobTemplate": {
            "spec": {
                "suspend": True,
                "backoffLimit": 1,
                "activeDeadlineSeconds": 43200,
                "ttlSecondsAfterFinished": 86400,
                "template": TEMPLATE,
            }
        }
    },
}


def _writer_job() -> dict:
    """Return the suspended Job that the CronJob controller creates for this schedule."""
    template = deepcopy(TEMPLATE)
    template["metadata"]["labels"].update(
        {
            "batch.kubernetes.io/controller-uid": "writer-uid",
            "batch.kubernetes.io/job-name": WRITER_JOB,
            "controller-uid": "writer-uid",
            "job-name": WRITER_JOB,
        }
    )
    spec = deepcopy(CRONJOB["spec"]["jobTemplate"]["spec"])
    spec.update(
        template=template,
        completionMode="NonIndexed",
        completions=1,
        manualSelector=False,
        parallelism=1,
        podReplacementPolicy="TerminatingOrFailed",
        selector={"matchLabels": {"batch.kubernetes.io/controller-uid": "writer-uid"}},
    )
    return {
        "metadata": {
            "name": WRITER_JOB,
            "uid": "writer-uid",
            "resourceVersion": "41",
            "annotations": {SCHEDULED_AT: "2026-12-02T04:00:00-08:00", "nrp.ai/username": "x"},
            "ownerReferences": [
                {
                    "apiVersion": "batch/v1",
                    "kind": "CronJob",
                    "name": WRITER_CRONJOB,
                    "uid": "cron-uid",
                    "controller": True,
                }
            ],
        },
        "spec": spec,
        "status": {"conditions": [{"type": "Suspended", "status": "True"}]},
    }


class Batch:
    def __init__(self, writer_job: dict | None = None) -> None:
        self.objects = {("cronjobs", WRITER_CRONJOB): deepcopy(CRONJOB)}
        if writer_job is not None:
            self.objects["jobs", WRITER_JOB] = writer_job
        self.patches: list[tuple[str, dict]] = []

    def get(self, resource: str, name: str) -> dict | None:
        return deepcopy(self.objects.get((resource, name)))

    def patch_job(self, name: str, body: dict) -> dict:
        self.patches.append((name, body))
        return deepcopy(self.objects["jobs", name])


def _unexpected_wait(_seconds: float) -> None:
    pytest.fail("The writer Job exists, so the coordinator must not wait.")


def run(batch: Batch, action: str, **overrides):
    options = {"now": lambda: NOW, "sleep": _unexpected_wait} | overrides
    return coordinate(
        batch,
        coordinator_job=COORDINATOR_JOB,
        writer_cronjob=WRITER_CRONJOB,
        preflight={"action": action},
        **options,
    )


def test_job_names_encode_the_schedule_time_like_the_cronjob_controller() -> None:
    """The live December 1 writer Job is the CronJob name plus Unix minutes of its schedule."""
    scheduled = datetime.fromisoformat("2026-12-01T04:00:00-08:00")
    assert scheduled_job_name(WRITER_CRONJOB, scheduled) == f"{WRITER_CRONJOB}-29935440"
    assert schedule_time(COORDINATOR_JOB) == SCHEDULED
    for name in ("ihv-reference-ingest-coordinator", "coordinator-0", "coordinator-12a"):
        with pytest.raises(ValueError, match="no CronJob schedule time"):
            schedule_time(name)


def test_index_action_starts_the_scheduled_writer_with_a_version_check() -> None:
    batch = Batch(_writer_job())
    assert run(batch, "index") == {
        "action": "index",
        "writer_job": WRITER_JOB,
        "writer_uid": "writer-uid",
        "applied": True,
    }
    assert batch.patches == [
        (
            WRITER_JOB,
            {
                "metadata": {
                    "resourceVersion": "41",
                    "annotations": {ACTION_ANNOTATION: "index"},
                },
                "spec": {"suspend": False},
            },
        )
    ]


def test_skip_action_records_skip_and_leaves_the_writer_suspended() -> None:
    batch = Batch(_writer_job())
    assert run(batch, "skip")["applied"] is True
    assert batch.patches == [
        (
            WRITER_JOB,
            {
                "metadata": {
                    "resourceVersion": "41",
                    "annotations": {ACTION_ANNOTATION: "skip"},
                }
            },
        )
    ]


def test_retry_reports_the_recorded_action_without_another_patch() -> None:
    writer_job = _writer_job()
    writer_job["metadata"]["annotations"][ACTION_ANNOTATION] = "index"
    writer_job["spec"]["suspend"] = False
    writer_job["status"] = {"startTime": NOW.isoformat(), "active": 1}
    batch = Batch(writer_job)
    assert run(batch, "skip") == {
        "action": "index",
        "writer_job": WRITER_JOB,
        "writer_uid": "writer-uid",
        "applied": False,
    }
    assert not batch.patches


def test_coordinator_waits_for_the_scheduled_writer_job() -> None:
    batch = Batch()
    waits: list[float] = []

    def wait(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 2:
            batch.objects["jobs", WRITER_JOB] = _writer_job()

    result = run(batch, "skip", now=lambda: NOW + timedelta(seconds=sum(waits)), sleep=wait)
    assert result["applied"] is True and len(waits) == 2


def test_coordinator_stops_waiting_for_a_missing_writer_job() -> None:
    batch = Batch()
    waits: list[float] = []
    with pytest.raises(TimeoutError, match=WRITER_JOB):
        run(
            batch,
            "index",
            now=lambda: NOW + timedelta(seconds=sum(waits)),
            sleep=waits.append,
        )
    assert waits and not batch.patches


def _ungated(cronjob: dict, _job: dict) -> None:
    cronjob["spec"]["jobTemplate"]["spec"].pop("suspend")


def _started(_cronjob: dict, job: dict) -> None:
    job["status"]["startTime"] = NOW.isoformat()


def _resumed(_cronjob: dict, job: dict) -> None:
    job["spec"]["suspend"] = False


def _other_node(_cronjob: dict, job: dict) -> None:
    job["spec"]["template"]["spec"]["nodeSelector"] = {"kubernetes.io/hostname": "other"}


def _pod_annotation(_cronjob: dict, job: dict) -> None:
    job["spec"]["template"]["metadata"]["annotations"] = {"inject": "true"}


def _extra_label(_cronjob: dict, job: dict) -> None:
    job["spec"]["template"]["metadata"]["labels"]["role"] = "trusted"


def _longer_deadline(_cronjob: dict, job: dict) -> None:
    job["spec"]["activeDeadlineSeconds"] = 86400


def _changed_template(cronjob: dict, _job: dict) -> None:
    template = cronjob["spec"]["jobTemplate"]["spec"]["template"]
    template["spec"]["containers"][0]["image"] = "newer"


def _other_owner(_cronjob: dict, job: dict) -> None:
    job["metadata"]["ownerReferences"][0]["uid"] = "other-cron"


def _other_schedule(_cronjob: dict, job: dict) -> None:
    job["metadata"]["annotations"][SCHEDULED_AT] = "2026-12-01T04:00:00-08:00"


def _unknown_record(_cronjob: dict, job: dict) -> None:
    job["metadata"]["annotations"][ACTION_ANNOTATION] = "later"


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_ungated, "does not create suspended Jobs"),
        (_started, "not the suspended Job"),
        (_resumed, "not the suspended Job"),
        (_other_node, "not the suspended Job"),
        (_pod_annotation, "not the suspended Job"),
        (_extra_label, "not the suspended Job"),
        (_longer_deadline, "not the suspended Job"),
        (_changed_template, "not the suspended Job"),
        (_other_owner, "not the scheduled run"),
        (_other_schedule, "not the scheduled run"),
        (_unknown_record, "unsupported recorded action"),
    ],
)
def test_coordinator_refuses_a_writer_job_it_cannot_verify(edit, message) -> None:
    batch = Batch(_writer_job())
    edit(batch.objects["cronjobs", WRITER_CRONJOB], batch.objects["jobs", WRITER_JOB])
    with pytest.raises(ValueError, match=message):
        run(batch, "index")
    assert not batch.patches


def test_coordinator_refuses_an_unknown_action_before_reading_the_api() -> None:
    batch = Batch(_writer_job())
    batch.objects.clear()
    with pytest.raises(ValueError, match="unsupported action"):
        run(batch, "maybe")


class _Response:
    def __init__(self, status: int, body: dict) -> None:
        self.status = status
        self.body = json.dumps(body).encode()

    def read(self) -> bytes:
        return self.body


def test_kubernetes_batch_sends_merge_patches_with_the_projected_token(
    tmp_path, monkeypatch
) -> None:
    """Send the bearer token, read a missing Job as None, and use JSON merge patches."""
    (tmp_path / "token").write_text("projected-token\n")
    requests = []
    replies = [_Response(404, {}), _Response(200, {"kind": "Job"}), _Response(409, {})]

    class Connection:
        def __init__(self, host: str, **_options: object) -> None:
            assert host == "kubernetes.default.svc"

        def request(self, method, path, *, body, headers) -> None:
            requests.append((method, path, body, headers))

        def getresponse(self) -> _Response:
            return replies.pop(0)

        def close(self) -> None:
            pass

    monkeypatch.setattr(reference_ingest_coordinator, "HTTPSConnection", Connection)
    monkeypatch.setattr(
        reference_ingest_coordinator.ssl, "create_default_context", lambda cafile: "tls"
    )
    batch = KubernetesBatch("ihv-cenic", tmp_path)
    assert batch.get("jobs", WRITER_JOB) is None
    assert batch.patch_job(WRITER_JOB, {"spec": {"suspend": False}}) == {"kind": "Job"}
    with pytest.raises(OSError, match="409"):
        batch.patch_job(WRITER_JOB, {"spec": {"suspend": False}})
    path = f"/apis/batch/v1/namespaces/ihv-cenic/jobs/{WRITER_JOB}"
    method, get_path, body, headers = requests[0]
    assert (method, get_path, body) == ("GET", path, None)
    assert headers["Authorization"] == "Bearer projected-token"
    method, patch_path, body, headers = requests[1]
    assert (method, patch_path, json.loads(body)) == (
        "PATCH",
        path,
        {"spec": {"suspend": False}},
    )
    assert headers["Authorization"] == "Bearer projected-token"
    assert headers["Content-Type"] == "application/merge-patch+json"
