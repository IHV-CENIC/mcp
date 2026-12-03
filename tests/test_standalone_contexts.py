"""Exercise standalone MCP archives and prepared native-publication handoffs."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

import pytest

from dev.images.image_push_pipeline import context_digest

ROOT = Path(__file__).resolve().parents[1]
IHV_ROOT = Path(os.environ.get("IHV_DIR", ROOT.parent / "ihv")).resolve()


def _install_like_the_recipe(recipe: Path, context: Path, image: Path) -> list[str]:
    """Apply the recipe's COPY steps below ``image`` and return its PYTHONPATH there.

    A relative destination is below the recipe's WORKDIR, ``/app``.
    """
    text = recipe.read_text().replace("\\\n", " ")
    assert re.findall(r"^WORKDIR (\S+)$", text, re.M) == ["/app"]
    copies = re.findall(r"^COPY (?!--from)(\S+) (\S+)$", text, re.M)
    assert len(copies) == len(re.findall(r"^COPY (?!--from)", text, re.M | re.I))
    for source, destination in copies:
        if not destination.startswith("/"):
            destination = "/app/" + destination.removeprefix("./")
        target = image / destination.lstrip("/")
        if (context / source).is_dir():
            shutil.copytree(context / source, target, dirs_exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(context / source, target)
    (value,) = re.findall(r"PYTHONPATH=(\S+)", text)
    return [str(image / entry.lstrip("/")) for entry in value.split(":")]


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
            recipe,
            "src/ihv/mcp_server.py",
            "requirements.txt",
            "common/io/subprocess_helpers.py",
        } <= names
        assert not any(name.startswith("mcp/") for name in names)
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
            assert "supervisord.conf" in names
        bundle.extractall(payload, filter="data")
    image = tmp_path / "image"
    python_path = _install_like_the_recipe(payload / recipe, payload, image)
    if recipe == "Dockerfile.combined":
        assert (image / "etc/supervisor/conf.d/supervisord.conf").is_file()
    # Run outside /app, so the import uses only the recipe's PYTHONPATH.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import common.io.subprocess_helpers as helper, ihv.indexing_state; "
            "import ihv.mcp_server_config, ihv.video_extract, ihv.video_transcription; "
            "print(ihv.indexing_state.__file__); print(helper.__file__)",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(python_path)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert [Path(line).relative_to(image).parts[:2] for line in result.stdout.split()] == [
        ("app", "src"),
        ("app", "common"),
    ]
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
        "Dockerfile": 0o644,
        "requirements.txt": 0o644,
        "src/ihv/app.py": 0o644,
        "scripts/run.sh": 0o755,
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


def _hand_off(tmp_path: Path, **environment: str) -> subprocess.CompletedProcess[str]:
    """Run the MCP builder on a prepared archive with a driver that records its input."""
    driver = tmp_path / "ihv/k8s/images/build_support_image_in_k8s.sh"
    driver.parent.mkdir(parents=True)
    driver.write_text(
        '#!/bin/sh\nprintf "%s" "$BUILD_CONTEXT_INPUT" > "$HANDOFF_RECORD"\nexit 97\n'
    )
    (tmp_path / "prepared.tgz").write_bytes(b"caller-owned")
    return subprocess.run(
        ["bash", str(ROOT / "scripts/build_mcp_image_in_k8s.sh")],
        env={
            **os.environ,
            "IHV_DIR": str(tmp_path / "ihv"),
            "BUILD_CONTEXT_INPUT": str(tmp_path / "prepared.tgz"),
            "HANDOFF_RECORD": str(tmp_path / "received"),
            **environment,
        },
        capture_output=True,
        text=True,
    )


def test_prepared_archive_is_owned_by_the_caller(tmp_path):
    """Pass an existing archive unchanged to the shared driver and retain its failure."""
    result = _hand_off(tmp_path)
    assert result.returncode == 97, result.stderr
    assert (tmp_path / "received").read_text() == str(tmp_path / "prepared.tgz")
    assert (tmp_path / "prepared.tgz").read_bytes() == b"caller-owned"


def test_builder_rejects_a_recipe_outside_the_context_root(tmp_path):
    """Stop a caller that still names the former ``mcp/`` recipe path before any build."""
    result = _hand_off(tmp_path, DOCKERFILE="mcp/Dockerfile")
    assert result.returncode == 2
    assert "Unknown MCP recipe: mcp/Dockerfile" in result.stderr
    assert not (tmp_path / "received").exists()


def test_a_shared_dependency_cannot_replace_an_mcp_file(tmp_path):
    """MCP and IHV files share one archive namespace, so a repeated name fails the export."""
    from scripts.prepare_context import prepare_context

    root, core = tmp_path / "mcp", tmp_path / "ihv"
    for path in (root / "Dockerfile", root / "requirements.txt", root / "src/ihv/app.py"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    (core / "src/ihv").mkdir(parents=True)
    (core / "src/ihv/app.py").write_text("")
    (root / "ihv-dependencies.json").write_text('{"source_files": ["src/ihv/app.py"]}')
    archive = tmp_path / "context.tgz"
    with pytest.raises(ValueError, match="src/ihv/app.py"):
        prepare_context(root, core, "Dockerfile", archive)
    assert not archive.exists()
