"""Extract image metadata, OCR text, captions, and base64 payloads for MCP indexers.

Image and video indexers call :func:`extract_image_text` to produce normalized metadata with
optional OCR and caption fields. Pillow is required for image I/O; Tesseract and the local BLIP
caption model remain optional. Direct OCR callers receive missing-dependency errors, but
the combined extractor intentionally skips unavailable OCR so one optional tool cannot block an
otherwise usable indexing run.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment]

try:
    import pytesseract  # type: ignore[import-not-found]  # pyright: ignore
except ImportError:
    pytesseract = None

try:
    from transformers import (  # type: ignore[import-not-found]
        BlipForConditionalGeneration,
        BlipProcessor,
    )
    import torch  # type: ignore[import-not-found]
except ImportError:
    BlipForConditionalGeneration = None
    BlipProcessor = None
    torch = None

_BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-base"
_BLIP_PROCESSOR: Any = None
_BLIP_MODEL: Any = None
_PILLOW_IMAGE_ERROR = (
    "PIL (Pillow) is required for image processing. Install with: pip install Pillow"
)
_PILLOW_BASE64_ERROR = "PIL (Pillow) is required. Install with: pip install Pillow"


@dataclass(frozen=True)
class ImageMetadata:
    """Normalized dimensions and encoding details for one image source.

    Attributes:
        source_path: POSIX-style path used by the indexer and stored record.
        width: Image width in pixels.
        height: Image height in pixels.
        format: Decoded image format, such as ``JPEG`` or ``PNG``.
        mode: Pillow pixel mode, such as ``RGB`` or ``RGBA``.
    """

    source_path: str
    width: int
    height: int
    format: str  # e.g., "JPEG", "PNG"
    mode: str  # e.g., "RGB", "RGBA"


@dataclass(frozen=True)
class ImageTextRecord:
    """Metadata plus optional OCR and caption output for one image.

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


def _require_pillow(*, error_message: str = _PILLOW_IMAGE_ERROR) -> Any:
    """Return the optional Pillow backend or raise its established dependency error.

    Args:
        error_message: Caller-specific message retained for public API compatibility.

    Returns:
        The imported Pillow ``Image`` module.

    Raises:
        ImportError: If Pillow is unavailable in the current runtime.
    """

    if Image is None:
        raise ImportError(error_message)
    return Image


def extract_image_metadata(image_path: str | Path) -> ImageMetadata:
    """Extract dimensions and encoding metadata from one image file.

    Args:
        image_path: Path to the image file.

    Returns:
        Normalized image metadata used by indexer records.

    Raises:
        ImportError: If Pillow is not installed.
        FileNotFoundError: If the image file does not exist.
    """

    image_backend = _require_pillow()
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    with image_backend.open(path) as img:
        return ImageMetadata(
            source_path=str(path.as_posix()),
            width=img.width,
            height=img.height,
            format=img.format or "unknown",
            mode=img.mode,
        )


def extract_ocr_text(image_path: str | Path) -> str:
    """Extract and trim text from one image with Tesseract OCR.

    Args:
        image_path: Path to the image file.

    Returns:
        Extracted text, or an empty string when Tesseract finds no text.

    Raises:
        ImportError: If Tesseract's Python binding or Pillow is not installed.
    """
    if pytesseract is None:
        raise ImportError(
            "pytesseract is required for OCR. Install with: pip install pytesseract"
        )

    path = Path(image_path)
    image_backend = _require_pillow()
    with image_backend.open(path) as img:
        text = pytesseract.image_to_string(img)
        return text.strip()


def generate_caption_local(image_path: str | Path) -> str:
    """Generate a caption with the optional local BLIP model.

    Args:
        image_path: Path to the image file.

    Returns:
        Trimmed BLIP caption, or an empty string when caption-model dependencies are absent.

    Raises:
        ImportError: If captioning is available but Pillow is not installed.
    """
    if BlipProcessor is None or BlipForConditionalGeneration is None or torch is None:
        return ""

    image_backend = _require_pillow()

    global _BLIP_PROCESSOR
    global _BLIP_MODEL

    processor_class: Any = BlipProcessor
    model_class: Any = BlipForConditionalGeneration
    if _BLIP_PROCESSOR is None or _BLIP_MODEL is None:
        _BLIP_PROCESSOR = processor_class.from_pretrained(_BLIP_MODEL_NAME)
        _BLIP_MODEL = model_class.from_pretrained(_BLIP_MODEL_NAME)

    path = Path(image_path)
    with image_backend.open(path).convert("RGB") as img:
        inputs = _BLIP_PROCESSOR(img, return_tensors="pt")
        output_ids = _BLIP_MODEL.generate(**inputs, max_new_tokens=32)
        caption = _BLIP_PROCESSOR.decode(output_ids[0], skip_special_tokens=True)
        return caption.strip()


def extract_image_text(
    image_path: str | Path, *, use_ocr: bool = True, use_caption: bool = False
) -> ImageTextRecord:
    """Build one normalized image record with requested OCR and caption output.

    Args:
        image_path: Path to the image file.
        use_ocr: Whether to attempt Tesseract text extraction.
        use_caption: Whether to attempt local BLIP caption generation.

    Returns:
        Image metadata plus any available OCR text and caption.

    Raises:
        ImportError: If Pillow is not installed, or if requested captioning requires Pillow.
        FileNotFoundError: If the image file does not exist.

    Tesseract dependency errors are intentionally suppressed: when ``use_ocr`` is true but the
    optional binding is unavailable, ``ocr_text`` is ``None`` and the image remains indexable.
    """
    meta = extract_image_metadata(image_path)

    ocr_text = None
    if use_ocr:
        try:
            ocr_text = extract_ocr_text(image_path)
        except ImportError:
            pass

    caption = None
    if use_caption:
        caption = generate_caption_local(image_path)

    return ImageTextRecord(
        source_path=meta.source_path,
        ocr_text=ocr_text,
        caption=caption,
        width=meta.width,
        height=meta.height,
        format=meta.format,
    )


def image_to_base64(image_path: str | Path) -> str:
    """Convert an image file to a base64-encoded byte string.

    Args:
        image_path: Path to the image file.

    Returns:
        Base64-encoded image data. Alpha-bearing inputs are flattened onto white JPEG pixels.

    Raises:
        ImportError: If Pillow is not installed.
    """

    image_backend = _require_pillow(error_message=_PILLOW_BASE64_ERROR)
    path = Path(image_path)
    with image_backend.open(path) as img:
        buffer = io.BytesIO()
        # Convert RGBA to RGB if needed
        if img.mode in ("RGBA", "LA", "P"):
            rgb_img = image_backend.new("RGB", img.size, (255, 255, 255))
            rgb_img.paste(img, mask=img.split()[-1] if img.mode == "RGBA" else None)
            rgb_img.save(buffer, format="JPEG")
        else:
            img.save(buffer, format=img.format or "JPEG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
