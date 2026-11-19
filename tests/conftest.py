"""Load standalone retrieval sources and the declared sibling IHV dependency."""

import os
from pathlib import Path
import sys

import tests

ROOT = Path(__file__).resolve().parents[1]
IHV_ROOT = Path(os.environ.get("IHV_DIR", ROOT.parent / "ihv")).resolve()
if not (IHV_ROOT / "common/io/subprocess_helpers.py").is_file():
    raise RuntimeError("Set IHV_DIR to the paired IHV checkout before running MCP checks.")
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(IHV_ROOT), str(IHV_ROOT / "tests")]
tests.__path__.append(str(IHV_ROOT / "tests"))
pytest_plugins = ["dev.checks.pytest_timeout_policy"]
