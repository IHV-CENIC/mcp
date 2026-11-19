"""Regression coverage for failure-log persistence in the MCP restart validator."""

from __future__ import annotations

import subprocess
from pathlib import Path

from tests.support.failure_log_kubectl_test_support import (
    ControllerFailureLogKubectlFake,
    write_controller_failure_log_kubectl_fake,
)
from tests.support.failure_log_s3_test_support import setup_fake_s3_failure_log_harness


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_restart_validator_persists_deployment_failure_logs(tmp_path: Path) -> None:
    """Persist a structured S3 triage bundle when the deployment rollout check fails."""
    validator = REPO_ROOT / "scripts" / "validate_mcp_restart_cronjob.sh"
    harness = setup_fake_s3_failure_log_harness(tmp_path)

    write_controller_failure_log_kubectl_fake(
        harness.fake_bin / "kubectl",
        ControllerFailureLogKubectlFake(
            resource_kind="deployment",
            resource_name="demo-deploy",
            selector="app=demo-deploy",
            pod_name="demo-deploy-pod",
            pods_output="NAME READY STATUS\ndemo-deploy-pod 1/1 CrashLoopBackOff",
            describe_output="deployment describe output",
            rollout_status_output="deployment rollout failed",
            rollout_fails=True,
            related_resource="rs",
            related_output="demo-rs 1 1 1",
            pod_describe_output="deployment pod describe output",
            pod_logs_output="deployment pod logs output",
            previous_pod_logs_output="deployment previous pod logs output",
            cronjob_name="demo-cron",
        ),
    )

    proc = subprocess.run(
        ["bash", str(validator), "demo-ns", "demo-cron", "demo-deploy"],
        check=False,
        capture_output=True,
        text=True,
        env=harness.env,
    )

    assert proc.returncode == 1
    bundle_dir = harness.single_persisted_bundle("deployment", "demo-ns", "demo-deploy")
    harness.assert_bundle_contains(
        bundle_dir,
        {
            "metadata.txt": "deployment rollout failed after restart validation",
            "deployment-describe.txt": "deployment describe output",
            "pods.txt": "demo-deploy-pod 1/1 CrashLoopBackOff",
            "demo-deploy-pod-logs.txt": "deployment pod logs output",
        },
    )
    harness.assert_persisted_uri_reported(proc.stderr, "deployment", "demo-ns", "demo-deploy")
