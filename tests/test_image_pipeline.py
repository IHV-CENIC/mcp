"""Keep MCP plans tied to their own payload and shared IHV publication inputs."""

import os
from pathlib import Path
import shutil

from scripts import image_pipeline as pipeline

ROOT = Path(__file__).resolve().parents[1]
IHV_ROOT = Path(os.environ.get("IHV_DIR", ROOT.parent / "ihv")).resolve()


def test_plan_tracks_declared_source_and_shared_recipes(tmp_path, monkeypatch):
    """Hash both owners while ignoring resource overrides unused by the build template."""
    core = tmp_path / "core"
    for name in (
        "common/config/__init__.py",
        "common/config/environment.py",
        "common/values/numeric_values.py",
        "common/io/subprocess_helpers.py",
        "common/values/time_helpers.py",
        "k8s/images/build_support_image_in_k8s.sh",
        "k8s/jobs/build-support-image.job.yaml",
        "k8s/images/k8s_image_build_common.sh",
        "k8s/images/k8s_runtime_images.sh",
        "splat/scripts/manifest_rendering.sh",
    ):
        destination = core / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(IHV_ROOT / name, destination)
    image = pipeline.IMAGES["mcp"]
    archive = tmp_path / "context.tgz"
    monkeypatch.setenv("BUILD_CONTEXT_INPUT", "must-not-leak")
    first = pipeline.prepare(ROOT, core, image, archive).inputs_sha256
    assert pipeline.prepare(ROOT, core, image, archive).inputs_sha256 == first
    monkeypatch.setenv("IMAGE_BUILD_RESOURCE_UNUSED_MEMORY", "20Gi")
    assert pipeline.prepare(ROOT, core, image, archive).inputs_sha256 == first
    helper = core / "common/values/time_helpers.py"
    helper.write_text(helper.read_text() + "\n# Changed shared source\n")
    changed = pipeline.prepare(ROOT, core, image, archive).inputs_sha256
    assert changed != first
    template = core / "k8s/jobs/build-support-image.job.yaml"
    template.write_text(template.read_text() + "\n# Changed build recipe\n")
    recipe_changed = pipeline.prepare(ROOT, core, image, archive).inputs_sha256
    assert recipe_changed != changed
    monkeypatch.setenv("KANIKO_IMAGE", "executor@sha256:" + "a" * 64)
    assert pipeline.prepare(ROOT, core, image, archive).inputs_sha256 != recipe_changed
