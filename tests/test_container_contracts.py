"""Preserve MCP container dependency and security contracts."""

from pathlib import Path

REPOSITORY_ROOT = ROOT = Path(__file__).resolve().parents[1]


def read_repo_file(relative_path):
    """Read an owned MCP source file."""
    return (ROOT / relative_path).read_text()


def test_mcp_images_reject_incompatible_installed_dependencies() -> None:
    """Make each maintained MCP image fail its build on an inconsistent Python graph."""

    for relative_path in (
        "Dockerfile",
        "Dockerfile.combined",
        "Dockerfile.gpu",
    ):
        source = (REPOSITORY_ROOT / relative_path).read_text(encoding="utf-8")
        assert "pip check" in source


def test_mcp_gpu_build_prefetch_is_explicitly_cpu_only() -> None:
    """Avoid probing a CUDA provider on the CPU-only image-builder node."""

    source = (REPOSITORY_ROOT / "Dockerfile.gpu").read_text(encoding="utf-8")

    assert "cuda=False" in source
    assert "providers=['CPUExecutionProvider']" in source
    assert "threads=1" in source


def test_public_mcp_manifest_requires_a_secret_backed_api_key() -> None:
    """Keep the canonical MCP deployment protected behind the public ingress."""
    contents = read_repo_file("k8s/mcp-gpu.yaml")
    assert "name: MCP_API_KEY" in contents
    assert "name: ihv-mcp-api-key" in contents
    assert "secretKeyRef:" in contents
    assert "tcpSocket:" in contents


def test_retired_mutable_cpu_mcp_manifest_stays_absent() -> None:
    """Do not restore the duplicate Docker Hub ``latest`` deployment."""
    assert not (ROOT / "k8s/mcp.yaml").exists()


def test_reference_ingestion_has_only_read_credentials():
    """Keep MCP reference synchronization on its dedicated read identity."""
    contents = read_repo_file("k8s/reference-ingest-cronjob.yaml")
    assert "name: s3-credentials" not in contents
    assert "name: s3-readonly-credentials" in contents
