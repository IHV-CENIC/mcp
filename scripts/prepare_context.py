"""Export MCP source and its declared IHV dependencies as a native image context."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ("Dockerfile", "Dockerfile.gpu", "Dockerfile.combined")


def _normalized_mode(member: tarfile.TarInfo) -> tarfile.TarInfo:
    """Keep only the executable bit, so the checkout umask cannot change the context."""
    member.mode = 0o755 if member.mode & 0o111 else 0o644
    return member


def prepare_context(root: Path, ihv_root: Path, recipe: str, output: Path) -> None:
    """Stage only maintained MCP files and explicit shared IHV source dependencies."""
    if recipe not in RECIPES:
        raise ValueError(f"Unknown MCP recipe: {recipe}")
    dependencies = json.loads((root / "ihv-dependencies.json").read_text())
    files = [
        (root / recipe, recipe),
        (root / "requirements.txt", "requirements.txt"),
    ]
    for directory in ("src", "scripts"):
        for path in sorted((root / directory).rglob("*")):
            if (
                not path.is_file()
                or any(
                    part == "__pycache__" or part == ".DS_Store" or part.startswith("._")
                    for part in path.parts
                )
                or path.suffix in {".pyc", ".pyo"}
            ):
                continue
            files.append((path, path.relative_to(root).as_posix()))
    if recipe == "Dockerfile.combined":
        files.append((root / "supervisord.conf", "supervisord.conf"))
    files.extend((ihv_root / name, name) for name in dependencies["source_files"])
    repeated = sorted(
        name for name, count in Counter(n for _, n in files).items() if count > 1
    )
    if repeated:
        raise ValueError(f"Repeated build context paths: {', '.join(repeated)}")
    for source, _ in files:
        if not source.is_file():
            raise FileNotFoundError(f"Missing declared build input: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as bundle:
        for source, name in files:
            bundle.add(source, arcname=name, recursive=False, filter=_normalized_mode)


def main() -> int:
    """Export a selected recipe using the sibling IHV checkout or IHV_DIR override."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=RECIPES, default="Dockerfile.gpu")
    parser.add_argument(
        "--ihv-dir",
        type=Path,
        default=Path(os.environ.get("IHV_DIR", ROOT.parent / "ihv")),
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare_context(ROOT, args.ihv_dir.resolve(), args.recipe, args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
