"""Preserve MCP failure-runtime contracts in the standalone manifest owner."""

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
# IHV pins this same runtime digest for every failure-logging consumer.
SHARED_RUNTIME_IMAGE = (
    "gitlab-registry.nrp-nautilus.io/ihv-cenic1/ihv/ihv-failure-runtime@sha256:"
    "305f68e3b1f946fbf1235ec03501089be3c5102ded41468e9042ef3cd7b9a707"
)


def _pod_specs(value):
    if isinstance(value, dict):
        if "containers" in value and "volumes" in value:
            yield value
        for child in value.values():
            yield from _pod_specs(child)
    elif isinstance(value, list):
        for child in value:
            yield from _pod_specs(child)


def test_runtime_code_is_initialized_before_consumers() -> None:
    """Preserve unique storage volumes and install executable code before other init jobs."""
    count = 0
    for directory in ("k8s",):
        for path in (ROOT / directory).glob("*.yaml"):
            if path.name.endswith(".configmap.yaml"):
                continue
            for document in yaml.safe_load_all(path.read_text()):
                for pod in _pod_specs(document):
                    volumes = {v["name"]: v for v in pod["volumes"]}
                    assert len(volumes) == len(pod["volumes"]), path
                    assert not any(
                        (v.get("configMap") or {}).get("name")
                        in {
                            "k8s-failure-logging-scripts",
                            "ihv-prometheus-alert-email-scripts",
                        }
                        for v in volumes.values()
                    ), path
                    installers = [
                        c
                        for c in pod.get("initContainers", [])
                        if c["name"] == "install-runtime-scripts"
                    ]
                    if not installers:
                        continue
                    count += 1
                    installer = installers[0]
                    assert pod["initContainers"][0] is installer
                    assert installer["image"].startswith(
                        "gitlab-registry.nrp-nautilus.io/ihv-cenic1/ihv/ihv-failure-runtime@sha256:"
                    )
                    assert installer["args"] == ["cp -R /opt/ihv-runtime/. /runtime/"]
                    volume_name = installer["volumeMounts"][0]["name"]
                    assert volumes[volume_name]["emptyDir"] == {}
                    assert any(
                        m["name"] == volume_name
                        for c in pod["containers"]
                        for m in c.get("volumeMounts", [])
                    )
                    for c in pod["containers"] + pod["initContainers"]:
                        assert all(m["name"] in volumes for m in c.get("volumeMounts", [])), (
                            path
                        )
    assert count == 2


def test_audited_consumers_pair_the_sender_runtime_with_archive_settings() -> None:
    """Keep both audited MCP consumers able to archive a future enabled notification."""
    DIRECTORIES = ("k8s",)

    expected = {"ihv-mcp-restart", "qdrant-restart"}
    found = set()
    for directory in DIRECTORIES:
        for path in (ROOT / directory).glob("*.yaml"):
            if path.name.endswith(".configmap.yaml"):
                continue
            for document in yaml.safe_load_all(path.read_text()):
                if not isinstance(document, dict) or document.get("kind") != "CronJob":
                    continue
                name = document["metadata"]["name"]
                if name not in expected:
                    continue
                assert name not in found, path
                found.add(name)
                pod = document["spec"]["jobTemplate"]["spec"]["template"]["spec"]
                for container in pod.get("initContainers", []) + pod["containers"]:
                    if "ihv-failure-runtime@" in container["image"]:
                        assert container["image"] == SHARED_RUNTIME_IMAGE, path
                sender = pod["containers"][0]
                env = {entry["name"]: entry for entry in sender["env"]}
                assert env["FAILURE_ALERT_AUDIT_URL"]["value"] == (
                    "http://ihv-alert-audit.ihv-cenic.svc:8080/"
                    "chirpstack-integration?event=alert_delivery"
                ), path
                namespace = document["metadata"].get("namespace")
                secret = (
                    "ihv-chirpstack-archive-deadman-token"
                    if namespace == "nrp-thingsboard"
                    else "map-sensor-ingestion-runtime"
                )
                assert env["FAILURE_ALERT_AUDIT_TOKEN"]["valueFrom"] == {
                    "secretKeyRef": {"name": secret, "key": "SENSOR_INGESTION_TOKEN"}
                }, path
    assert found == expected


def test_qdrant_wrapper_uses_package_imports_and_shared_service_account_tls():
    """Resolve mounted wrapper imports and retain authenticated service-account TLS."""
    source = (ROOT / "k8s/qdrant.yaml").read_text()
    assert "/k8s/run_with_python_failure_logging.py" not in source
    assert "k8s.run_with_python_failure_logging" not in source
    assert "from k8s.k8s_service_account import" not in source
    assert "k8s.failure_logging.run_with_python_failure_logging" in source
    assert "from k8s.runtime.k8s_service_account import" in source
    assert "ctx = build_service_account_ssl_context()" in source


def test_mcp_restart_runs_the_runtime_bash_wrapper() -> None:
    """Run the Bash wrapper from the package layout that the shared runtime installs."""
    from k8s.runtime import k8s_service_account

    cronjob = next(
        document
        for document in yaml.safe_load_all((ROOT / "k8s/mcp-gpu.yaml").read_text())
        if isinstance(document, dict)
        and document.get("kind") == "CronJob"
        and document["metadata"]["name"] == "ihv-mcp-restart"
    )
    pod = cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    wrapper = pod["containers"][0]["command"][0]
    assert wrapper.startswith("/scripts/k8s/failure_logging/")
    # The runtime image copies the IHV k8s package to /scripts.
    runtime_source = Path(k8s_service_account.__file__).resolve().parents[2]
    assert (runtime_source / wrapper.removeprefix("/scripts/")).is_file()
