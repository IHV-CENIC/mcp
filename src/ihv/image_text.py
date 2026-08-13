"""Extract OCR text and local captions for MCP image and video indexers.

This module owns optional Tesseract and BLIP dependency lifecycle plus combined text-record
construction. :mod:`ihv.image_metadata` remains the direct Pillow and image-source metadata
owner.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ihv import image_metadata as _image_metadata

try:
    import pytesseract as _PYTESSERACT  # type: ignore[import-not-found]  # pyright: ignore
except ImportError:
    _PYTESSERACT = None

try:
    from transformers import (  # type: ignore[import-not-found]
        BlipForConditionalGeneration as _BLIP_MODEL_CLASS,
        BlipProcessor as _BLIP_PROCESSOR_CLASS,
    )
    import torch as _TORCH  # type: ignore[import-not-found]
except ImportError:
    _BLIP_MODEL_CLASS = None
    _BLIP_PROCESSOR_CLASS = None
    _TORCH = None

_BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-base"
_BLIP_PROCESSOR: Any = None
_BLIP_MODEL: Any = None


@dataclass(frozen=True)
class ImageTextRecord:
    """Contain metadata plus optional OCR and caption output for one image.

    Attributes:
        source_path: POSIX-style path of the source image.
        ocr_text: Extracted Tesseract text, when OCR was requested and available.
        caption: Local BLIP caption, when captioning was requested and available.
        width: Image width in pixels.
        height: Image height in pixels.
        format: Decoded image format, such as ``JPEG`` or ``PNG``.
    """

    source_path: str
    ocr_text: str | None
    caption: str | None
    width: int
    height: int
    format: str


def _extract_ocr_text(image_path: str | Path) -> str:
    """Extract and trim text from one image with Tesseract OCR.

    Args:
        image_path: Path to the image file.

    Returns:
        Extracted text, or an empty string when Tesseract finds no text.

    Raises:
        ImportError: If Tesseract's Python binding or Pillow is not installed.
    """

    if _PYTESSERACT is None:
        raise ImportError(
            "pytesseract is required for OCR. Install with: pip install pytesseract"
        )

    image_backend = _image_metadata.require_pillow()
    with image_backend.open(Path(image_path)) as image:
        return _PYTESSERACT.image_to_string(image).strip()


def _generate_caption_local(image_path: str | Path) -> str:
    """Generate a caption with the optional local BLIP model.

    Args:
        image_path: Path to the image file.

    Returns:
        Trimmed BLIP caption, or an empty string when caption-model dependencies are absent.

    Raises:
        ImportError: If captioning is available but Pillow is not installed.
    """

    if _BLIP_PROCESSOR_CLASS is None or _BLIP_MODEL_CLASS is None or _TORCH is None:
        return ""

    image_backend = _image_metadata.require_pillow()

    global _BLIP_PROCESSOR
    global _BLIP_MODEL

    processor_class: Any = _BLIP_PROCESSOR_CLASS
    model_class: Any = _BLIP_MODEL_CLASS
    if _BLIP_PROCESSOR is None or _BLIP_MODEL is None:
        _BLIP_PROCESSOR = processor_class.from_pretrained(_BLIP_MODEL_NAME)
        _BLIP_MODEL = model_class.from_pretrained(_BLIP_MODEL_NAME)

    with image_backend.open(Path(image_path)).convert("RGB") as image:
        inputs = _BLIP_PROCESSOR(image, return_tensors="pt")
        output_ids = _BLIP_MODEL.generate(**inputs, max_new_tokens=32)
        return _BLIP_PROCESSOR.decode(output_ids[0], skip_special_tokens=True).strip()


def extract_image_text(
    image_path: str | Path,
    *,
    use_ocr: bool = True,
    use_caption: bool = False,
) -> ImageTextRecord:
    """Build one normalized image record with requested OCR and caption output.

    Tesseract dependency errors are intentionally suppressed: when OCR is requested but its
    optional binding is unavailable, ``ocr_text`` is ``None`` and the image remains indexable.

    Args:
        image_path: Path to the image file.
        use_ocr: Whether to attempt Tesseract text extraction.
        use_caption: Whether to attempt local BLIP caption generation.

    Returns:
        Image metadata plus any available OCR text and caption.

    Raises:
        ImportError: If Pillow is not installed.
        FileNotFoundError: If the image file does not exist.
    """

    metadata = _image_metadata.extract_image_metadata(image_path)

    ocr_text = None
    if use_ocr:
        try:
            ocr_text = _extract_ocr_text(image_path)
        except ImportError:
            pass

    caption = _generate_caption_local(image_path) if use_caption else None
    return ImageTextRecord(
        source_path=metadata.source_path,
        ocr_text=ocr_text,
        caption=caption,
        width=metadata.width,
        height=metadata.height,
        format=metadata.format,
    )


__all__ = ["ImageTextRecord", "extract_image_text"]
