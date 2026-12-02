"""Exercise standalone MCP archives and prepared native-publication handoffs."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from dev.images.image_push_pipeline import context_digest

ROOT = Path(__file__).resolve().parents[1]
IHV_ROOT = Path(os.environ.get("IHV_DIR", ROOT.parent / "ihv")).resolve()


@pytest.mark.parametrize("recipe", ["Dockerfile", "Dockerfile.gpu", "Dockerfile.combined"])
def test_standalone_archive_is_complete_without_the_old_source_tree(tmp_path, recipe):
    """Export each real recipe and import its runtime from the isolated payload."""
    archive = tmp_path / "context.tgz"
    command = [
        sys.executable,
        str(ROOT / "scripts/prepare_context.py"),
        "--recipe",
        recipe,
        "--ihv-dir",
        str(IHV_ROOT),
        "--output",
        str(archive),
    ]
    subprocess.run(command, check=True)
    payload = tmp_path / "payload"
    with tarfile.open(archive) as bundle:
        names = set(bundle.getnames())
        assert {
            f"mcp/{recipe}",
            "mcp/src/ihv/mcp_server.py",
            "requirements.txt",
            "common/io/subprocess_helpers.py",
        } <= names
        assert not any(
            "__pycache__" in name
            or ".DS_Store" in name
            or "qdrant_storage" in name
            or ".secret." in name
            for name in names
        )
        helper = bundle.extractfile("common/io/subprocess_helpers.py")
        assert helper is not None
        assert helper.read() == (IHV_ROOT / "common/io/subprocess_helpers.py").read_bytes()
        if recipe == "Dockerfile.combined":
            assert "mcp/supervisord.conf" in names
        bundle.extractall(payload, filter="data")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import ihv.indexing_state, ihv.mcp_server_config; "
            "import ihv.video_extract, ihv.video_transcription",
        ],
        cwd=payload,
        env={**os.environ, "PYTHONPATH": str(payload) + os.pathsep + str(payload / "mcp/src")},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    before = context_digest(archive)
    subprocess.run(command, check=True)
    assert context_digest(archive) == before


def test_exported_modes_do_not_depend_on_the_checkout_umask(tmp_path):
    """A checkout made with umask 0000 exports the same modes and digest as one with 022."""
    from scripts.prepare_context import prepare_context

    def export(name: str, file_mode: int, executable_mode: int) -> Path:
        root, core = tmp_path / name / "mcp", tmp_path / name / "ihv"
        files = {
            root / "Dockerfile": "FROM scratch\n",
            root / "requirements.txt": "",
            root / "src/ihv/app.py": "print(1)\n",
            root / "scripts/run.sh": "#!/bin/sh\n",
            core / "common/shared.py": "VALUE = 1\n",
        }
        for path, text in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            path.chmod(file_mode)
        (root / "scripts/run.sh").chmod(executable_mode)
        (root / "ihv-dependencies.json").write_text('{"source_files": ["common/shared.py"]}')
        archive = tmp_path / f"{name}.tgz"
        prepare_context(root, core, "Dockerfile", archive)
        return archive

    runner_checkout = export("umask-0000", 0o666, 0o777)
    local_checkout = export("umask-022", 0o644, 0o755)
    with tarfile.open(runner_checkout) as bundle:
        modes = {member.name: member.mode for member in bundle.getmembers()}
    assert modes == {
        "mcp/Dockerfile": 0o644,
        "requirements.txt": 0o644,
        "mcp/src/ihv/app.py": 0o644,
        "mcp/scripts/run.sh": 0o755,
        "common/shared.py": 0o644,
    }
    assert context_digest(runner_checkout) == context_digest(local_checkout)


def test_missing_declared_dependency_fails_before_export(tmp_path):
    """Reject an incomplete paired IHV checkout instead of creating a partial archive."""
    archive = tmp_path / "context.tgz"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/prepare_context.py"),
            "--ihv-dir",
            str(tmp_path / "missing-core"),
            "--output",
            str(archive),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Missing declared build input" in result.stderr
    assert not archive.exists()


def test_prepared_archive_is_owned_by_the_caller(tmp_path):
    """Pass an existing archive unchanged to the shared driver and retain its failure."""
    core = tmp_path / "ihv"
    driver = core / "k8s/images/build_support_image_in_k8s.sh"
    driver.parent.mkdir(parents=True)
    driver.write_text(
        '#!/bin/sh\nprintf "%s" "$BUILD_CONTEXT_INPUT" > "$HANDOFF_RECORD"\nexit 97\n'
    )
    archive = tmp_path / "prepared.tgz"
    archive.write_bytes(b"caller-owned")
    before = hashlib.sha256(archive.read_bytes()).hexdigest()
    record = tmp_path / "received"
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/build_mcp_image_in_k8s.sh")],
        env={
            **os.environ,
            "IHV_DIR": str(core),
            "BUILD_CONTEXT_INPUT": str(archive),
            "HANDOFF_RECORD": str(record),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 97, result.stderr
    assert record.read_text() == str(archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == before
