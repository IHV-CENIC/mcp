"""Verify one fixed GPU writer, native terminal status and preflight isolation."""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest

from ihv.reference_ingest_coordinator import (
    SLOT,
    _TEMPLATE,
    capture_slot,
    coordinate,
)


NOW = datetime(2026, 11, 27, 12, 34, tzinfo=UTC)
PARENT = {
    "metadata": {"name": "ihv-reference-ingest-nightly-29929714", "uid": "parent-uid"},
    "spec": {"activeDeadlineSeconds": 43200},
    "status": {"startTime": NOW.isoformat()},
}
TEMPLATE = {
    "activeDeadlineSeconds": 43200,
    "backoffLimit": 1,
    "ttlSecondsAfterFinished": 86400,
    "template": {"spec": {"containers": [{"name": "index-papers", "image": "immutable"}]}},
}


class Batch:
    def __init__(self):
        self.slot = None
        self.creates = []
        self.deletes = []
        self.previous_parent = None
        self.lose_reply = False
        self.running = False

    def get(self, name):
        if name == PARENT["metadata"]["name"]:
            return deepcopy(PARENT)
        return deepcopy(self.slot if name == SLOT else self.previous_parent)

    def delete(self, name, *, uid):
        assert name == SLOT and self.slot["metadata"]["uid"] == uid
        self.deletes.append(uid)
        self.slot = None

    def create(self, body):
        self.creates.append(body)
        self.slot = deepcopy(body)
        self.slot["metadata"]["uid"] = "gpu-uid"
        self.slot["status"] = (
            {"active": 1}
            if self.running
            else {"conditions": [{"type": "Complete", "status": "True"}]}
        )
        if self.lose_reply:
            raise OSError("connection closed after create")
        return deepcopy(self.slot)


def run(batch, snapshot, action):
    return coordinate(
        batch,
        parent_name=PARENT["metadata"]["name"],
        parent_uid=PARENT["metadata"]["uid"],
        writer_spec=TEMPLATE,
        snapshot=snapshot,
        decision=lambda: {"action": action},
        now=lambda: NOW,
        sleep=lambda _: pytest.fail("The terminal fake writer should not be polled."),
    )


def test_skip_requests_no_gpu_and_requires_unchanged_writer_slot():
    batch = Batch()
    snapshot = capture_slot(batch, now=NOW)
    assert run(batch, snapshot, "skip") == {"action": "skip"}
    assert not batch.creates
    batch.slot = {
        "metadata": {"uid": "other"},
        "status": {"conditions": [{"type": "Complete", "status": "True"}]},
    }
    with pytest.raises(ValueError, match="slot changed"):
        run(batch, snapshot, "skip")


def test_changed_source_creates_one_exact_child_and_resumes_after_lost_reply():
    batch = Batch()
    snapshot = capture_slot(batch, now=NOW)
    batch.lose_reply = True
    assert run(batch, snapshot, "index")["writer_uid"] == "gpu-uid"
    assert run(batch, snapshot, "index")["writer_uid"] == "gpu-uid"
    (body,) = batch.creates
    assert body["metadata"]["name"] == SLOT
    assert body["metadata"]["ownerReferences"] == [
        {
            "name": PARENT["metadata"]["name"],
            "uid": "parent-uid",
            "apiVersion": "batch/v1",
            "kind": "Job",
            "controller": True,
        }
    ]
    assert body["spec"]["template"] == TEMPLATE["template"]
    assert body["spec"]["parallelism"] == body["spec"]["completions"] == 1
    assert body["spec"]["podReplacementPolicy"] == "Failed"
    assert body["spec"]["ttlSecondsAfterFinished"] >= PARENT["spec"]["activeDeadlineSeconds"]
    assert TEMPLATE["ttlSecondsAfterFinished"] == 86400


def test_foreign_active_writer_and_native_failure_fail_closed():
    batch = Batch()
    snapshot = capture_slot(batch, now=NOW)
    run(batch, snapshot, "index")
    batch.slot["status"] = {"conditions": [{"type": "Failed", "status": "True"}]}
    with pytest.raises(RuntimeError, match="failed"):
        run(batch, snapshot, "index")
    batch.slot["metadata"]["ownerReferences"][0]["uid"] = "other-parent"
    batch.slot["status"] = {"active": 1}
    with pytest.raises(ValueError, match="active"):
        capture_slot(batch, now=NOW, owner_uid="parent-uid")


@pytest.mark.parametrize("result", ["complete", "vanish", "modified"])
def test_coordinator_observes_same_writer_through_terminal_state(result):
    batch = Batch()
    batch.running = True
    snapshot = capture_slot(batch, now=NOW)
    polls = []

    def finish(delay):
        polls.append(delay)
        if result == "vanish":
            batch.slot = None
        else:
            batch.slot["status"] = {"conditions": [{"type": "Complete", "status": "True"}]}
            if result == "modified":
                batch.slot["spec"]["parallelism"] = 2

    def dispatch():
        return coordinate(
            batch,
            parent_name=PARENT["metadata"]["name"],
            parent_uid=PARENT["metadata"]["uid"],
            writer_spec=TEMPLATE,
            snapshot=snapshot,
            decision=lambda: {"action": "index"},
            now=lambda: NOW + timedelta(seconds=sum(polls)),
            sleep=finish,
        )

    if result == "vanish":
        with pytest.raises(ValueError, match="active GPU writer"):
            dispatch()
    elif result == "modified":
        with pytest.raises(ValueError, match="does not match"):
            dispatch()
    else:
        assert dispatch() == {"action": "index", "writer_uid": "gpu-uid"}
    assert polls == [5] and len(batch.creates) == 1


def test_coordinator_rejects_expired_snapshot_before_submitting():
    batch = Batch()
    snapshot = capture_slot(batch, now=NOW - timedelta(seconds=901))
    with pytest.raises(ValueError, match="expired"):
        run(batch, snapshot, "index")
    assert not batch.creates


@pytest.mark.parametrize("previous_finished", [False, True])
def test_changed_input_hands_off_an_old_slot_only_after_its_parent_finishes(previous_finished):
    batch = Batch()
    complete = {"conditions": [{"type": "Complete", "status": "True"}]}
    batch.previous_parent = {
        "metadata": {"name": "old-parent", "uid": "old-parent-uid"},
        "status": complete if previous_finished else {"active": 1},
    }
    batch.slot = {
        "metadata": {
            "uid": "previous-writer-uid",
            "annotations": {_TEMPLATE: "0" * 64},
            "ownerReferences": [
                {
                    "kind": "Job",
                    "name": "old-parent",
                    "uid": "old-parent-uid",
                    "controller": True,
                }
            ],
        },
        "status": complete,
    }
    snapshot = capture_slot(batch, now=NOW)
    if previous_finished:
        assert run(batch, snapshot, "index") == {"action": "index", "writer_uid": "gpu-uid"}
        assert batch.deletes == ["previous-writer-uid"] and len(batch.creates) == 1
    else:
        with pytest.raises(ValueError, match="parent has not reached"):
            run(batch, snapshot, "index")
        assert not batch.deletes and not batch.creates
