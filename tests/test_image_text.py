"""Regression tests for optional MCP image-text extraction and ownership."""

from __future__ import annotations

from pathlib import Path

import pytest

from ihv import image_metadata, image_text

REPO_ROOT = Path(__file__).resolve().parents[1]


def _metadata() -> image_metadata.ImageMetadata:
    """Return one deterministic image metadata record for text-composition tests."""

    return image_metadata.ImageMetadata(
        source_path="images/row.jpg",
        width=640,
        height=480,
        format="JPEG",
        mode="RGB",
    )


def test_combined_extractor_skips_unavailable_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain metadata when the requested optional OCR backend cannot load."""

    def raise_missing_ocr(_path: str | Path) -> str:
        """Model the optional OCR dependency not being installed."""

        raise ImportError("pytesseract unavailable")

    monkeypatch.setattr(
        image_text._image_metadata, "extract_image_metadata", lambda _: _metadata()
    )
    monkeypatch.setattr(image_text, "_extract_ocr_text", raise_missing_ocr)

    record = image_text.extract_image_text("images/row.jpg", use_ocr=True)

    assert record == image_text.ImageTextRecord(
        source_path="images/row.jpg",
        ocr_text=None,
        caption=None,
        width=640,
        height=480,
        format="JPEG",
    )


def test_combined_extractor_keeps_empty_caption_when_backend_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve an explicit empty caption when optional model dependencies are absent."""

    monkeypatch.setattr(
        image_text._image_metadata, "extract_image_metadata", lambda _: _metadata()
    )
    monkeypatch.setattr(image_text, "_BLIP_PROCESSOR_CLASS", None)
    monkeypatch.setattr(image_text, "_BLIP_MODEL_CLASS", None)
    monkeypatch.setattr(image_text, "_TORCH", None)

    record = image_text.extract_image_text(
        "images/row.jpg",
        use_ocr=False,
        use_caption=True,
    )

    assert record.caption == ""


def test_enabled_text_backends_use_the_metadata_owners_pillow_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Route OCR and caption image access through the one Pillow dependency boundary."""

    monkeypatch.setattr(image_metadata, "_PIL_IMAGE", None)
    monkeypatch.setattr(image_text, "_PYTESSERACT", object())
    monkeypatch.setattr(image_text, "_BLIP_PROCESSOR_CLASS", object())
    monkeypatch.setattr(image_text, "_BLIP_MODEL_CLASS", object())
    monkeypatch.setattr(image_text, "_TORCH", object())

    for operation in (image_text._extract_ocr_text, image_text._generate_caption_local):
        with pytest.raises(ImportError, match=r"PIL \(Pillow\) is required"):
            operation(Path("missing.jpg"))


def test_image_consumers_import_direct_owner_without_legacy_surface() -> None:
    """Keep production imports direct and the retired mixed module absent."""

    assert image_text.__all__ == ["ImageTextRecord", "extract_image_text"]
    for retired_name in (
        "ImageMetadata",
        "extract_image_metadata",
        "extract_ocr_text",
        "generate_caption_local",
        "image_to_base64",
    ):
        assert retired_name not in vars(image_text)

    assert not (REPO_ROOT / "src/ihv/image_extract.py").exists()
    for relative_path in (
        "src/ihv/image_indexer.py",
        "src/ihv/video_extract.py",
    ):
        source = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
        assert "from ihv.image_text import extract_image_text" in source
        assert "image_extract" not in source
