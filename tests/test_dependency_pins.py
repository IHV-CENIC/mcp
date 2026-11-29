"""Preserve reviewed MCP image dependencies after repository extraction."""

from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("relative_path", "expected_fragments"),
    [
        (
            "Dockerfile.gpu",
            (
                "nvidia/cuda:12.9.1-cudnn-runtime-ubuntu24.04",
                "pip==26.2.1",
                "onnxruntime-gpu==1.29.0",
            ),
        ),
        ("Dockerfile.combined", ("qdrant/qdrant:v1.19.0",)),
        ("k8s/qdrant.yaml", ("qdrant/qdrant:v1.19.0", "memory: 1280Mi")),
        (
            "Dockerfile",
            (
                "python:3.14.7-slim-trixie@sha256:ce40764625a4ff50df3548277632e7f96c4e77fe75fa848aae9885476e7df5a4",
            ),
        ),
    ],
)
def test_container_dependencies_use_reviewed_stable_versions(
    relative_path, expected_fragments
):
    """Keep MCP installs and runtime images on reviewed dependency versions."""
    source = (ROOT / relative_path).read_text()
    for fragment in expected_fragments:
        assert fragment in source


def test_third_party_images_do_not_restore_latest_tags():
    """Keep MCP Qdrant images off unreviewed rolling tags."""
    for relative_path in ("Dockerfile.combined", "k8s/qdrant.yaml"):
        source = (ROOT / relative_path).read_text()
        for fragment in (
            "qdrant/qdrant:latest",
            "nerfstudio-project/nerfstudio:latest",
            "bitnami/kubectl:latest",
        ):
            assert fragment not in source


def test_python_dependency_compatibility_holds_remain_explicit():
    """Retain upstream compatibility holds with the standalone dependency owner."""
    runtime = (ROOT / "requirements.txt").read_text()
    development = (ROOT / "requirements-dev.txt").read_text()
    assert "portalocker <4" in runtime
    assert "MCP SDK <2" in runtime
    assert "mypy>=2.3.1" in development
    assert "httpx2>=2.12.0" in development
