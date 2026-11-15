"""Keep MCP failure wrappers on the dedicated log endpoint."""

from collections.abc import Iterator
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_MANIFESTS = ("k8s/qdrant.yaml",)


def _containers(value: object) -> Iterator[dict[str, object]]:
    """Yield every Kubernetes container mapping nested in parsed manifest data."""

    if isinstance(value, dict):
        containers = value.get("containers")
        if isinstance(containers, list):
            for container in containers:
                if isinstance(container, dict):
                    yield container
        for child in value.values():
            yield from _containers(child)
    elif isinstance(value, list):
        for child in value:
            yield from _containers(child)


def _uses_failure_log_wrapper(container: dict[str, object]) -> bool:
    """Return whether one container invokes a Python or rclone failure-log wrapper."""

    command = container.get("command", [])
    if not isinstance(command, list):
        return False
    return any(
        isinstance(argument, str) and "run_with_" in argument and "failure_logging" in argument
        for argument in command
    )


def test_failure_log_wrappers_map_the_dedicated_endpoint_from_the_s3_secret() -> None:
    """Keep each deployed wrapper independent of the generic S3 endpoint name."""

    wrapper_count = 0
    for relative_path in RUNTIME_MANIFESTS:
        documents = yaml.safe_load_all((REPO_ROOT / relative_path).read_text(encoding="utf-8"))
        for container in _containers(list(documents)):
            if not _uses_failure_log_wrapper(container):
                continue
            wrapper_count += 1
            environment = {
                item["name"]: item
                for item in container.get("env", [])
                if isinstance(item, dict) and isinstance(item.get("name"), str)
            }
            endpoint = environment["LOG_S3_ENDPOINT_URL"]
            secret_ref = endpoint["valueFrom"]["secretKeyRef"]
            assert secret_ref["key"] == "S3_ENDPOINT_URL"

    assert wrapper_count == 1
