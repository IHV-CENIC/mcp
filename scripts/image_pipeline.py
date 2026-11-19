"""Plan and publish standalone MCP images with shared IHV native controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from dev.images.image_push_pipeline import (
    Image,
    PreparedImage,
    builder_environment,
    context_digest,
    publish,
)
from dev.images.image_build_lifecycle import reconcile

ROOT = Path(__file__).resolve().parents[1]
IMAGES = {
    key: Image(name, "scripts/build_mcp_image_in_k8s.sh", (("DOCKERFILE", recipe),))
    for key, name, recipe in (
        ("mcp", "ihv-mcp", "mcp/Dockerfile"),
        ("mcp-gpu", "ihv-mcp-gpu", "mcp/Dockerfile.gpu"),
        ("mcp-combined", "ihv-mcp-combined", "mcp/Dockerfile.combined"),
    )
}


def prepare(root: Path, ihv_root: Path, image: Image, archive: Path) -> PreparedImage:
    """Hash the exported MCP payload and both owners' publication recipes."""
    subprocess.run(
        ["bash", image.builder],
        cwd=root,
        env={
            **builder_environment(image),
            "IHV_DIR": str(ihv_root),
            "BUILD_CONTEXT_OUTPUT": str(archive),
        },
        check=True,
    )
    recipes = {
        "mcp/scripts/build_mcp_image_in_k8s.sh": root / image.builder,
        "mcp/scripts/prepare_context.py": root / "scripts/prepare_context.py",
        "mcp/ihv-dependencies.json": root / "ihv-dependencies.json",
        **{
            "ihv/" + name: ihv_root / name
            for name in (
                "k8s/images/build_support_image_in_k8s.sh",
                "k8s/jobs/build-support-image.job.yaml",
                "k8s/images/k8s_image_build_common.sh",
                "k8s/images/k8s_runtime_images.sh",
                "splat/scripts/manifest_rendering.sh",
            )
        },
    }
    inputs = {
        "version": 1,
        "context": context_digest(archive),
        "image": image.name,
        "environment": image.environment,
        "recipes": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in recipes.items()
        },
        "overrides": {
            name: os.environ[name]
            for name in (
                "KANIKO_IMAGE",
                "IMAGE_ARCHIVE_PUBLISHER_IMAGE",
                "K8S_GIT_CLONE_IMAGE",
            )
            if name in os.environ
        },
    }
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return PreparedImage(image, archive, digest)


def main() -> int:
    """Export an MCP image, publish it, or reconcile an earlier native build."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", choices=IMAGES, default="mcp-gpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--reconcile", action="store_true")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.reconcile:
        reconcile(args.report)
        return 0
    ihv_root = Path(os.environ.get("IHV_DIR", ROOT.parent / "ihv")).resolve()
    (ROOT / "tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as temporary:
        prepared = prepare(ROOT, ihv_root, IMAGES[args.image], Path(temporary) / "context.tgz")
        if args.publish:
            result = publish(ROOT, prepared, args.report)
        else:
            result = {
                "image": prepared.image.name,
                "inputs_sha256": prepared.inputs_sha256,
                "status": "planned",
            }
            args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
