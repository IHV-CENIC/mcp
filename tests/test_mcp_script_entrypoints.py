"""Regression coverage for explicit MCP script package paths."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import os
import json

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
IHV_ROOT = Path(os.environ.get("IHV_DIR", REPO_ROOT.parent / "ihv")).resolve()
MCP_CLI_MODULES = (
    ("ihv.index_papers", "index_papers.py"),
    ("ihv.index_code", "index_code.py"),
    ("ihv.index_images", "index_images.py"),
    ("ihv.index_videos", "index_videos.py"),
    ("ihv.extract_papers", "extract_papers.py"),
    ("ihv.chunk_pages", "chunk_pages.py"),
    ("ihv.embed_chunks", "embed_chunks.py"),
    ("ihv.upsert_points", "upsert_points.py"),
    ("ihv.qdrant_counts", "qdrant_counts.py"),
    ("ihv.smoke_mcp_sse", "smoke_mcp_sse.py"),
)
IMAGE_RECIPES = ("Dockerfile", "Dockerfile.combined", "Dockerfile.gpu")
IMAGE_CONSUMERS = (
    "k8s/reference-ingest-cronjob.yaml",
    "k8s/mcp-gpu.yaml",
    "scripts/render_reference_ingest_preflight.py",
    "supervisord.conf",
)
MCP_SERVER_RUNTIME_COMMANDS = {
    "Dockerfile": 'CMD ["python", "-m", "ihv.mcp_server"]',
    "Dockerfile.gpu": 'CMD ["python", "-m", "ihv.mcp_server"]',
    "supervisord.conf": "command=python -m ihv.mcp_server",
    "k8s/mcp-gpu.yaml": "exec python -m ihv.mcp_server",
}


def test_mcp_scripts_do_not_restore_path_mutating_bootstrap() -> None:
    """Keep the retired direct-script bootstrap absent."""

    bootstrap_path = REPO_ROOT / "scripts" / "mcp_script_bootstrap.py"
    assert not bootstrap_path.exists()


def test_mcp_image_builder_allows_large_bounded_publishes_to_finish() -> None:
    """Keep the caller wait aligned with large CUDA image publication time."""

    source = (IHV_ROOT / "k8s/images/build_support_image_in_k8s.sh").read_text(
        encoding="utf-8"
    )

    assert (
        'WAIT_TIMEOUT=2h "${root}/k8s/jobs/wait_job.sh" "${job_name}" "${K8S_NAMESPACE}"'
        in source
    )


def test_mcp_images_stage_shared_runtime_owners() -> None:
    """Keep every MCP runtime and its minimal build context import-complete."""

    copy_contract = "COPY common/ ./common/"
    for relative_path in (
        "Dockerfile",
        "Dockerfile.combined",
        "Dockerfile.gpu",
    ):
        assert copy_contract in (REPO_ROOT / relative_path).read_text(encoding="utf-8")

    declared = json.loads((REPO_ROOT / "ihv-dependencies.json").read_text())["source_files"]
    assert set(declared) == {
        "common/config/__init__.py",
        "common/config/environment.py",
        "common/values/numeric_values.py",
        "common/io/subprocess_helpers.py",
        "common/values/time_helpers.py",
    }


def test_mcp_runtime_entrypoints_configure_the_package_path() -> None:
    """Keep development and container entrypoints explicit about the package path."""

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "PYTHONPATH=src:../ihv ./.venv/bin/python -m ihv.mcp_server" in readme
    assert "PYTHONPATH=src:../ihv python -m ihv.<entrypoint>" in readme

    for relative_path in IMAGE_RECIPES:
        source = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
        assert "PYTHONPATH=/app/src:/app" in source

    # Each image owns its package path, so a consumer works with the previous image too.
    for relative_path in (*IMAGE_RECIPES, *IMAGE_CONSUMERS):
        source = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
        assert "/app/mcp" not in source
        assert "export PYTHONPATH" not in source


def _mcp_containers():
    """Yield each maintained container that runs an MCP image."""
    for relative_path in ("k8s/mcp-gpu.yaml", "k8s/reference-ingest-cronjob.yaml"):
        for document in yaml.safe_load_all((REPO_ROOT / relative_path).read_text()):
            spec = (document or {}).get("spec", {})
            spec = spec.get("jobTemplate", {}).get("spec", spec)
            pod = spec.get("template", {}).get("spec", {})
            for container in (*pod.get("initContainers", []), *pod.get("containers", [])):
                if "/ihv-mcp" in container["image"]:
                    yield f"{relative_path}:{container['name']}", container


def test_mcp_containers_run_modules_from_the_image_workdir() -> None:
    """Old images import ``common`` only from WORKDIR ``/app`` through ``python -m``."""
    containers = dict(_mcp_containers())
    assert set(containers) == {
        "k8s/mcp-gpu.yaml:ihv-mcp",
        "k8s/reference-ingest-cronjob.yaml:index-papers",
    }
    for name, container in containers.items():
        assert "workingDir" not in container, name
        assert all(e["name"] != "PYTHONPATH" for e in container.get("env", [])), name
        script = " ".join(container.get("command", []) + container.get("args", []))
        assert "python -m ihv." in script, name
        assert "cd " not in script, name


def test_mcp_cli_modules_replace_script_facades() -> None:
    """Keep retrieval and operational commands on package-owned CLI modules."""

    for module_name, script_name in MCP_CLI_MODULES:
        module_spec = find_spec(module_name)
        assert module_spec is not None
        assert module_spec.origin is not None

        source = Path(module_spec.origin).read_text(encoding="utf-8")
        assert 'if __name__ == "__main__":' in source
        assert not (REPO_ROOT / "scripts" / script_name).exists()

    ingestion_manifest = (REPO_ROOT / "k8s" / "reference-ingest-cronjob.yaml").read_text(
        encoding="utf-8"
    )
    assert "python -m ihv.index_papers" in ingestion_manifest
    assert "scripts/index_papers.py" not in ingestion_manifest

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for module_name in (
        "ihv.extract_papers",
        "ihv.chunk_pages",
        "ihv.embed_chunks",
        "ihv.upsert_points",
        "ihv.qdrant_counts",
        "ihv.smoke_mcp_sse",
    ):
        assert f"PYTHONPATH=src:../ihv python -m {module_name}" in readme
    assert "scripts/chunk_pages.py" not in readme
    assert "scripts/embed_chunks.py" not in readme
    assert "scripts/extract_papers.py" not in readme
    assert "scripts/upsert_points.py" not in readme
    assert "scripts/qdrant_counts.py" not in readme
    assert "scripts/smoke_mcp_sse.py" not in readme


def test_mcp_server_uses_the_package_entrypoint_without_a_script_facade() -> None:
    """Keep every MCP server runtime on the canonical package module."""

    assert not (REPO_ROOT / "scripts" / "run_mcp_server.py").exists()
    assert (REPO_ROOT / "src" / "ihv" / "mcp_server.py").exists()

    for relative_path, command in MCP_SERVER_RUNTIME_COMMANDS.items():
        source = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
        assert command in source
        assert "run_mcp_server.py" not in source


def test_mcp_workstation_production_runtime_stays_retired() -> None:
    """Do not restore the local MCP server, ngrok tunnel, or login-time supervisor."""

    for script_name in (
        "install_launchagent.sh",
        "macos_bootstrap.sh",
        "ngrok_tunnel.sh",
        "uninstall_launchagent.sh",
    ):
        assert not (REPO_ROOT / "scripts" / script_name).exists()
