"""Keep the prior index checkpoint readable when a save is interrupted."""

from pathlib import Path
from typing import Any

import pytest

from ihv import indexing_state


def test_interrupted_save_preserves_prior_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial serialization must not replace the last complete checkpoint."""
    path = tmp_path / "reference_papers_state.json"
    indexing_state.save_state(path, {"version": 1, "docs": {"paper.pdf": {"hash": "old"}}})
    before = path.read_bytes()

    def interrupted_dump(value: Any, handle: Any, **kwargs: Any) -> None:
        handle.write('{"docs":')
        raise OSError("interrupted checkpoint write")

    monkeypatch.setattr(indexing_state.json, "dump", interrupted_dump)
    with pytest.raises(OSError, match="interrupted checkpoint"):
        indexing_state.save_state(path, {"version": 1, "docs": {"paper.pdf": {"hash": "new"}}})
    assert path.read_bytes() == before
    assert indexing_state.load_state(path)["docs"]["paper.pdf"]["hash"] == "old"
    assert list(tmp_path.iterdir()) == [path]


def test_successful_save_replaces_complete_checkpoint(tmp_path: Path) -> None:
    """Repeated saves retain JSON semantics and macOS sidecar filtering."""
    path = tmp_path / "nested" / "state.json"
    indexing_state.save_state(path, {"version": 1, "docs": {"old.pdf": {}}})
    indexing_state.save_state(path, {"version": 1, "docs": {"new.pdf": {}, "._new.pdf": {}}})
    state = indexing_state.load_state(path)
    assert state["docs"] == {"new.pdf": {}}
    assert state["generated_at"]
    assert list(path.parent.iterdir()) == [path]


def test_invalid_checkpoint_fails_closed(tmp_path: Path) -> None:
    """Do not silently reset invalid state and lose prior document identities."""
    path = tmp_path / "state.json"
    path.write_bytes(b"\x00" * 10)
    with pytest.raises(ValueError):
        indexing_state.load_state(path)


def test_failed_file_sync_preserves_prior_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A storage sync error must leave the old checkpoint intact."""
    path = tmp_path / "state.json"
    indexing_state.save_state(path, {"version": 1, "docs": {"old.pdf": {}}})
    before = path.read_bytes()

    def failed_sync(descriptor: int) -> None:
        raise OSError("checkpoint sync failed")

    monkeypatch.setattr(indexing_state.os, "fsync", failed_sync)
    with pytest.raises(OSError, match="checkpoint sync failed"):
        indexing_state.save_state(path, {"version": 1, "docs": {"new.pdf": {}}})
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_replacement_preserves_existing_permissions_and_unicode(tmp_path: Path) -> None:
    """Atomic replacement must preserve access and UTF-8 document names."""
    path = tmp_path / "state.json"
    indexing_state.save_state(path, {"version": 1, "docs": {}})
    path.chmod(0o640)
    indexing_state.save_state(path, {"version": 1, "docs": {"étude.pdf": {}}})
    assert path.stat().st_mode & 0o777 == 0o640
    assert "étude.pdf" in path.read_text(encoding="utf-8")
    assert indexing_state.load_state(path)["docs"] == {"étude.pdf": {}}
