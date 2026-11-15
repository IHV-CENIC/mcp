"""Regression tests for the direct MCP image-metadata owner."""

from __future__ import annotations

from pathlib import Path

import pytest

from ihv import image_metadata


def test_image_metadata_owner_exposes_exact_surface() -> None:
    """Keep Pillow access and source metadata on one explicit owner surface."""

    assert image_metadata.__all__ == [
        "ImageMetadata",
        "extract_image_metadata",
        "require_pillow",
    ]
    assert "image_to_base64" not in vars(image_metadata)


def test_image_metadata_requires_pillow(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raise the established dependency error through the shared Pillow guard."""

    monkeypatch.setattr(image_metadata, "_PIL_IMAGE", None)

    for operation in (
        image_metadata.require_pillow,
        lambda: image_metadata.extract_image_metadata(Path("missing.jpg")),
    ):
        with pytest.raises(ImportError, match=r"PIL \(Pillow\) is required"):
            operation()


def test_extract_image_metadata_normalizes_source_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Project Pillow dimensions and encoding fields into the immutable record."""

    image_path = tmp_path / "row.jpg"
    image_path.touch()

    class OpenImage:
        """Model the fields and context lifecycle exposed by a Pillow image."""

        width = 640
        height = 480
        format = "JPEG"
        mode = "RGB"

        def __enter__(self) -> "OpenImage":
            """Return the opened image value."""

            return self

        def __exit__(self, *_: object) -> None:
            """Close the fake context without suppressing errors."""

            return None

    class PillowBackend:
        """Open only the expected test image."""

        @staticmethod
        def open(path: Path) -> OpenImage:
            """Return one deterministic image after checking its source path."""

            assert path == image_path
            return OpenImage()

    monkeypatch.setattr(image_metadata, "_PIL_IMAGE", PillowBackend)

    metadata = image_metadata.extract_image_metadata(image_path)

    assert metadata == image_metadata.ImageMetadata(
        source_path=image_path.as_posix(),
        width=640,
        height=480,
        format="JPEG",
        mode="RGB",
    )
