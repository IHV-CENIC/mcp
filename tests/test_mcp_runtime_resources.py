"""Resource-boundary coverage for the always-on MCP server and batch indexer."""

from __future__ import annotations

import ast
import builtins
from io import StringIO
import json
from pathlib import Path
import signal
import time
import urllib.request
from typing import Any

import pytest
import yaml

from k8s.runtime import k8s_service_account


REPO_ROOT = Path(__file__).resolve().parents[1]


def _documents(relative_path: str) -> list[dict[str, Any]]:
    """Load non-empty Kubernetes YAML documents from a repository path."""

    return [
        document
        for document in yaml.safe_load_all((REPO_ROOT / relative_path).read_text())
        if document is not None
    ]


def _safe_restart_script() -> str:
    cronjob = next(
        document for document in _documents("k8s/qdrant.yaml") if document["kind"] == "CronJob"
    )
    pod_spec = cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    container = next(item for item in pod_spec["containers"] if item["name"] == "safe-restart")
    return container["args"][0]


def test_mcp_api_uses_cpu_while_batch_indexing_owns_the_gpu() -> None:
    """Keep a GPU out of the idle API and on the bounded ingestion Job."""

    deployment = next(
        document
        for document in _documents("k8s/mcp-gpu.yaml")
        if document["kind"] == "Deployment" and document["metadata"]["name"] == "ihv-mcp"
    )
    pod_spec = deployment["spec"]["template"]["spec"]
    api = deployment["spec"]["template"]["spec"]["containers"][0]
    api_env = {entry["name"]: entry.get("value") for entry in api["env"]}
    assert api_env["EMBEDDING_CUDA"] == "0"
    assert api_env["HYBRID_BM25_REFRESH_SECONDS"] == "21600"
    assert "nvidia.com/gpu" not in api["resources"]["requests"]
    assert "nvidia.com/gpu" not in api["resources"]["limits"]
    assert api["resources"] == {
        "requests": {"cpu": "1", "memory": "2Gi"},
        "limits": {"cpu": "1200m", "memory": "2400Mi"},
    }
    qdrant_affinity = pod_spec["affinity"]["podAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"
    ][0]
    assert qdrant_affinity == {
        "labelSelector": {"matchLabels": {"app": "qdrant"}},
        "topologyKey": "kubernetes.io/hostname",
    }

    cronjob = next(
        document
        for document in _documents("k8s/reference-ingest-cronjob.yaml")
        if document["kind"] == "CronJob"
    )
    job_spec = cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    indexer = job_spec["containers"][0]
    indexer_env = {entry["name"]: entry.get("value") for entry in indexer["env"]}
    assert indexer_env["EMBEDDING_CUDA"] == "1"
    assert indexer["resources"]["requests"]["nvidia.com/gpu"] == "1"
    assert indexer["resources"]["limits"]["nvidia.com/gpu"] == "1"

    payload_indexer = next(
        container
        for container in job_spec["initContainers"]
        if container["name"] == "ensure-qdrant-payload-indexes"
    )
    payload_index_script = payload_indexer["args"][0]
    assert "for field_name in chunk_level doc_id" in payload_index_script
    assert "/collections/ihv_chunks/index?wait=true" in payload_index_script
    assert payload_indexer["resources"] == {
        "requests": {"cpu": "50m", "memory": "64Mi"},
        "limits": {"cpu": "50m", "memory": "64Mi"},
    }


def test_qdrant_prefers_west_without_forcing_its_region() -> None:
    qdrant = next(
        document
        for document in _documents("k8s/qdrant.yaml")
        if document["kind"] == "StatefulSet" and document["metadata"]["name"] == "qdrant"
    )
    pod = qdrant["spec"]["template"]["spec"]
    west_preference = pod["affinity"]["nodeAffinity"][
        "preferredDuringSchedulingIgnoredDuringExecution"
    ]
    assert west_preference == [
        {
            "weight": 100,
            "preference": {
                "matchExpressions": [
                    {
                        "key": "topology.kubernetes.io/region",
                        "operator": "In",
                        "values": ["us-west"],
                    }
                ]
            },
        }
    ]
    assert "nodeSelector" not in pod


def test_qdrant_restart_moves_mcp_with_its_required_pod_affinity() -> None:
    documents = _documents("k8s/qdrant.yaml")
    role = next(document for document in documents if document["kind"] == "Role")
    assert {
        "apiGroups": ["apps"],
        "resources": ["deployments"],
        "resourceNames": ["ihv-mcp"],
        "verbs": ["get", "patch"],
    } in role["rules"]
    cronjob = next(document for document in documents if document["kind"] == "CronJob")
    job_spec = cronjob["spec"]["jobTemplate"]["spec"]
    assert job_spec["backoffLimit"] == 6
    assert job_spec["podReplacementPolicy"] == "Failed"
    assert job_spec["template"]["spec"]["terminationGracePeriodSeconds"] == 1500
    script = _safe_restart_script()
    ast.parse(script)
    steps = (
        'patch_replicas(mcp_url, f"deployment/{mcp_name}", 0)',
        "wait_for_no_pods(mcp_selector)",
        'patch_replicas(resource_url, f"{resource_kind}/{resource_name}", 0)',
        "time.sleep(detach_grace_seconds)",
        'patch_replicas(resource_url, f"{resource_kind}/{resource_name}", 1)',
        "qdrant_pod = wait_for_ready_pod(",
        'patch_replicas(mcp_url, f"deployment/{mcp_name}", 1)',
        "mcp_pod = wait_for_ready_pod(",
        "if qdrant_node != mcp_node:",
    )
    positions = [script.index(step) for step in steps]
    assert positions == sorted(positions)


@pytest.mark.parametrize(
    ("failure_stage", "restore_fails"),
    [("stop", False), ("stop", True), ("start", False), ("terminate", False)],
)
def test_qdrant_restart_restores_replicas_after_qdrant_patch_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure_stage: str,
    restore_fails: bool,
) -> None:
    script = _safe_restart_script()
    for key, value in {
        "POD_NAMESPACE": "ihv-cenic",
        "JOB_NAME": "qdrant-restart-test",
        "TARGET_RESOURCE_KIND": "statefulsets",
        "TARGET_RESOURCE_NAME": "qdrant",
        "TARGET_LABEL_SELECTOR": "app=qdrant",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(k8s_service_account, "build_service_account_ssl_context", lambda: None)
    original_open = builtins.open

    def open_token(path: str, *args: Any, **kwargs: Any) -> Any:
        if path == "/var/run/secrets/kubernetes.io/serviceaccount/token":
            return StringIO("test-token")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_token)
    termination_handler: list[Any] = []
    monkeypatch.setattr(
        signal, "signal", lambda _signal, handler: termination_handler.append(handler)
    )
    termination_sent = False

    def sleep(seconds: int) -> None:
        nonlocal termination_sent
        if failure_stage == "terminate" and seconds == 10 and not termination_sent:
            termination_sent = True
            termination_handler[0](signal.SIGTERM, None)

    monkeypatch.setattr(time, "sleep", sleep)
    actions: list[tuple[str, int]] = []
    workload_replicas = {"mcp": 1, "qdrant": 1}
    marker: str | None = None
    qdrant_start_attempts = 0
    qdrant_shutdown_lists = 0

    class Response:
        status = 200

        def __init__(self, result: dict[str, Any]) -> None:
            self.result = result

        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_args: Any) -> None:
            pass

        def read(self) -> bytes:
            return json.dumps(self.result).encode()

    def urlopen(request: urllib.request.Request, **_kwargs: Any) -> Response:
        nonlocal qdrant_start_attempts, qdrant_shutdown_lists, marker
        url = request.full_url
        workload_urls = ("/deployments/ihv-mcp", "/statefulsets/qdrant")
        if request.method == "GET" and url.endswith(workload_urls):
            name = "mcp" if url.endswith("/deployments/ihv-mcp") else "qdrant"
            return Response(
                {
                    "spec": {"replicas": workload_replicas[name]},
                    "metadata": {"annotations": {"ihv.org/qdrant-restart-job": marker}},
                }
            )
        if request.method == "GET" and "/pods?" in url:
            if (
                failure_stage == "terminate"
                and "app%3Dqdrant" in url
                and workload_replicas["qdrant"] == 0
            ):
                qdrant_shutdown_lists += 1
                if qdrant_shutdown_lists <= 3:
                    return Response({"items": [{"metadata": {"name": "qdrant-0"}}]})
            return Response({"items": []})
        assert request.method == "PATCH"
        payload = json.loads(request.data or b"{}")
        if "metadata" in payload:
            marker = payload["metadata"]["annotations"]["ihv.org/qdrant-restart-job"]
            return Response({})
        desired_replicas = payload["spec"]["replicas"]
        name = "mcp" if url.endswith("/deployments/ihv-mcp") else "qdrant"
        actions.append((name, desired_replicas))
        if name == "qdrant" and desired_replicas == 1:
            qdrant_start_attempts += 1
        injected_qdrant_error = name == "qdrant" and (
            (failure_stage == "stop" and desired_replicas == 0)
            or (
                failure_stage == "start"
                and desired_replicas == 1
                and qdrant_start_attempts == 1
            )
        )
        injected_mcp_error = restore_fails and name == "mcp" and desired_replicas == 1
        if injected_qdrant_error or injected_mcp_error:
            result = Response({"error": "injected failure"})
            result.status = 503
            return result
        workload_replicas[name] = desired_replicas
        return Response({"spec": {"replicas": desired_replicas}})

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(SystemExit) as failure:
        exec(compile(script, "qdrant-restart", "exec"), {})
    assert failure.value.code == 1
    expected = [("mcp", 0), ("qdrant", 0)]
    if failure_stage == "start":
        expected.extend([("qdrant", 1), ("qdrant", 1)])
    if failure_stage == "terminate":
        expected.append(("qdrant", 1))
    expected.append(("mcp", 1))
    assert actions == expected
    error = capsys.readouterr().err
    if failure_stage == "terminate":
        assert "Restart Pod was terminated; restoring service replicas." in error
        assert qdrant_shutdown_lists == 4
    else:
        failed_scale = 0 if failure_stage == "stop" else 1
        assert f"Failed scaling statefulsets/qdrant to {failed_scale}: HTTP 503" in error
    assert workload_replicas["qdrant"] == 1
    if restore_fails:
        assert "Could not restore MCP replicas" in error
        assert workload_replicas["mcp"] == 0
    else:
        assert "Could not restore MCP replicas" not in error
        assert workload_replicas["mcp"] == 1


@pytest.mark.parametrize(
    ("initial_mcp", "initial_qdrant", "initial_marker", "expected_actions"),
    [
        (0, 0, "qdrant-restart-test", [("qdrant", 1), ("mcp", 1)]),
        (0, 1, "qdrant-restart-test", [("qdrant", 0), ("qdrant", 1), ("mcp", 1)]),
        (1, 0, "qdrant-restart-test", [("mcp", 0), ("qdrant", 1), ("mcp", 1)]),
        (0, 0, None, []),
        (1, 1, "other-job", []),
    ],
)
def test_qdrant_restart_resumes_after_pod_loss(
    monkeypatch: pytest.MonkeyPatch,
    initial_mcp: int,
    initial_qdrant: int,
    initial_marker: str | None,
    expected_actions: list[tuple[str, int]],
) -> None:
    for key, value in {
        "POD_NAMESPACE": "ihv-cenic",
        "JOB_NAME": "qdrant-restart-test",
        "TARGET_RESOURCE_KIND": "statefulsets",
        "TARGET_RESOURCE_NAME": "qdrant",
        "TARGET_LABEL_SELECTOR": "app=qdrant",
        "DETACH_GRACE_SECONDS": "300",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(k8s_service_account, "build_service_account_ssl_context", lambda: None)
    monkeypatch.setattr(signal, "signal", lambda *_args: None)
    original_open = builtins.open

    def open_token(path: str, *args: Any, **kwargs: Any) -> Any:
        if path == "/var/run/secrets/kubernetes.io/serviceaccount/token":
            return StringIO("test-token")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_token)
    sleeps: list[int] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    workload_replicas = {"mcp": initial_mcp, "qdrant": initial_qdrant}
    marker = initial_marker
    actions: list[tuple[str, int]] = []

    class Response:
        status = 200

        def __init__(self, result: dict[str, Any]) -> None:
            self.result = result

        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_args: Any) -> None:
            pass

        def read(self) -> bytes:
            return json.dumps(self.result).encode()

    def urlopen(request: urllib.request.Request, **_kwargs: Any) -> Response:
        nonlocal marker
        url = request.full_url
        if "/pods?" in url:
            name = "mcp" if "ihv-mcp" in url else "qdrant"
            items = []
            if workload_replicas[name] == 1:
                items = [
                    {
                        "spec": {"nodeName": "west-node"},
                        "status": {"conditions": [{"type": "Ready", "status": "True"}]},
                    }
                ]
            return Response({"items": items})
        name = "mcp" if url.endswith("/deployments/ihv-mcp") else "qdrant"
        if request.method == "GET":
            return Response(
                {
                    "spec": {"replicas": workload_replicas[name]},
                    "metadata": {"annotations": {"ihv.org/qdrant-restart-job": marker}},
                }
            )
        assert request.method == "PATCH"
        payload = json.loads(request.data or b"{}")
        if "metadata" in payload:
            marker = payload["metadata"]["annotations"]["ihv.org/qdrant-restart-job"]
            return Response({})
        desired = payload["spec"]["replicas"]
        actions.append((name, desired))
        workload_replicas[name] = desired
        return Response({"spec": {"replicas": desired}})

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    if initial_marker != "qdrant-restart-test":
        with pytest.raises(SystemExit):
            exec(compile(_safe_restart_script(), "qdrant-restart", "exec"), {})
        assert actions == []
        assert marker == initial_marker
        return
    exec(compile(_safe_restart_script(), "qdrant-restart", "exec"), {})
    assert actions == expected_actions
    assert workload_replicas == {"mcp": 1, "qdrant": 1}
    assert marker is None
    assert 300 in sleeps


def test_qdrant_restart_fails_the_job_without_retry_after_services_return() -> None:
    """Stop Job retries once the restart has scaled both services back to one replica."""

    cronjob = next(
        document for document in _documents("k8s/qdrant.yaml") if document["kind"] == "CronJob"
    )
    job_spec = cronjob["spec"]["jobTemplate"]["spec"]
    assert job_spec["podFailurePolicy"] == {
        "rules": [
            {
                "action": "FailJob",
                "onExitCodes": {
                    "containerName": "safe-restart",
                    "operator": "In",
                    "values": [3],
                },
            }
        ]
    }


@pytest.mark.parametrize(("mcp_ready_after", "exit_code"), [(3000, None), (None, 3)])
def test_qdrant_restart_waits_longer_for_mcp_than_for_qdrant(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mcp_ready_after: int | None,
    exit_code: int | None,
) -> None:
    """Allow a slow MCP image pull, and end with code 3 when MCP never becomes ready."""

    for key, value in {
        "POD_NAMESPACE": "ihv-cenic",
        "JOB_NAME": "qdrant-restart-test",
        "TARGET_RESOURCE_KIND": "statefulsets",
        "TARGET_RESOURCE_NAME": "qdrant",
        "TARGET_LABEL_SELECTOR": "app=qdrant",
        "ROLLOUT_TIMEOUT_SECONDS": "900",
        "MCP_READY_TIMEOUT_SECONDS": "7200",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(k8s_service_account, "build_service_account_ssl_context", lambda: None)
    monkeypatch.setattr(signal, "signal", lambda *_args: None)
    original_open = builtins.open

    def open_token(path: str, *args: Any, **kwargs: Any) -> Any:
        if path == "/var/run/secrets/kubernetes.io/serviceaccount/token":
            return StringIO("test-token")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_token)
    clock = [0.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setattr(
        time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    workload_replicas = {"mcp": 1, "qdrant": 1}
    mcp_started_at: list[float] = []
    marker: str | None = None
    actions: list[tuple[str, int]] = []

    class Response:
        status = 200

        def __init__(self, result: dict[str, Any]) -> None:
            self.result = result

        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_args: Any) -> None:
            pass

        def read(self) -> bytes:
            return json.dumps(self.result).encode()

    def urlopen(request: urllib.request.Request, **_kwargs: Any) -> Response:
        nonlocal marker
        url = request.full_url
        if "/pods?" in url:
            name = "mcp" if "ihv-mcp" in url else "qdrant"
            if workload_replicas[name] == 0:
                return Response({"items": []})
            ready = name == "qdrant" or (
                mcp_ready_after is not None
                and bool(mcp_started_at)
                and clock[0] - mcp_started_at[-1] >= mcp_ready_after
            )
            condition = {"type": "Ready", "status": "True" if ready else "False"}
            pod = {"spec": {"nodeName": "west-node"}, "status": {"conditions": [condition]}}
            return Response({"items": [pod]})
        name = "mcp" if url.endswith("/deployments/ihv-mcp") else "qdrant"
        if request.method == "GET":
            return Response(
                {
                    "spec": {"replicas": workload_replicas[name]},
                    "metadata": {"annotations": {"ihv.org/qdrant-restart-job": marker}},
                }
            )
        assert request.method == "PATCH"
        payload = json.loads(request.data or b"{}")
        if "metadata" in payload:
            marker = payload["metadata"]["annotations"]["ihv.org/qdrant-restart-job"]
            return Response({})
        desired = payload["spec"]["replicas"]
        actions.append((name, desired))
        if name == "mcp" and desired == 1:
            mcp_started_at.append(clock[0])
        workload_replicas[name] = desired
        return Response({"spec": {"replicas": desired}})

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    script = _safe_restart_script()
    if exit_code is None:
        exec(compile(script, "qdrant-restart", "exec"), {})
    else:
        with pytest.raises(SystemExit) as failure:
            exec(compile(script, "qdrant-restart", "exec"), {})
        assert failure.value.code == exit_code
        assert clock[0] - mcp_started_at[0] >= 7200
        assert "Timed out waiting for deployment/ihv-mcp to become ready." in (
            capsys.readouterr().err
        )
    assert actions == [("mcp", 0), ("qdrant", 0), ("qdrant", 1), ("mcp", 1)]
    assert workload_replicas == {"mcp": 1, "qdrant": 1}
    assert marker is None
