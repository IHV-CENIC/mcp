"""Image metadata and text extraction.

This module supports indexing images into Qdrant by extracting text via OCR and
optionally generating captions.

Key behaviors:
- Pillow is required for reading image metadata and pixel data.
- Tesseract OCR is optional; if unavailable, callers can choose to fail (by
    calling `extract_ocr_text`) or to proceed without OCR (via `extract_image_text`,
    which suppresses ImportError).
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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
_BLIP_PROCESSOR: BlipProcessor | None = None
_BLIP_MODEL: BlipForConditionalGeneration | None = None


@dataclass(frozen=True)
class ImageMetadata:
    """Metadata extracted from an image file."""

    source_path: str
    width: int
    height: int
    format: str  # e.g., "JPEG", "PNG"
    mode: str  # e.g., "RGB", "RGBA"


@dataclass(frozen=True)
class ImageTextRecord:
    """Text extracted from an image via OCR and/or captioning."""

    source_path: str
    ocr_text: str | None
    caption: str | None
    width: int
    height: int
    format: str


def extract_image_metadata(image_path: str | Path) -> ImageMetadata:
    """
    Extract metadata from an image file.

    Args:
        image_path: Path to image file

    Returns:
        `ImageMetadata` with dimensions and format info.

    Raises:
        ImportError: If PIL is not installed
        FileNotFoundError: If image file doesn't exist
    """
    if Image is None:
        raise ImportError(
            "PIL (Pillow) is required for image processing. Install with: pip install Pillow"
        )

    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    with Image.open(path) as img:
        return ImageMetadata(
            source_path=str(path.as_posix()),
            width=img.width,
            height=img.height,
            format=img.format or "unknown",
            mode=img.mode,
        )


def extract_ocr_text(image_path: str | Path) -> str:
    """
    Extract text from image using OCR (Tesseract).

    Args:
        image_path: Path to image file

    Returns:
        Extracted text (empty string if no text found).

    Raises:
        ImportError: If pytesseract is not installed
    """
    if pytesseract is None:
        raise ImportError(
            "pytesseract is required for OCR. Install with: pip install pytesseract"
        )
    if Image is None:
        raise ImportError(
            "PIL (Pillow) is required for image processing. Install with: pip install Pillow"
        )

    path = Path(image_path)
    with Image.open(path) as img:
        text = pytesseract.image_to_string(img)
        return text.strip()


def generate_caption_local(image_path: str | Path) -> str:
    """
    Generate image caption using a local vision model.

    Note:
        This uses BLIP when `transformers` + `torch` are installed. If the
        dependencies are missing, this returns an empty string.

    Args:
        image_path: Path to image file

    Returns:
        Generated caption
    """
    if BlipProcessor is None or BlipForConditionalGeneration is None or torch is None:
        return ""
    if Image is None:
        raise ImportError(
            "PIL (Pillow) is required for image processing. Install with: pip install Pillow"
        )

    global _BLIP_PROCESSOR
    global _BLIP_MODEL

    if _BLIP_PROCESSOR is None or _BLIP_MODEL is None:
        _BLIP_PROCESSOR = BlipProcessor.from_pretrained(_BLIP_MODEL_NAME)
        _BLIP_MODEL = BlipForConditionalGeneration.from_pretrained(_BLIP_MODEL_NAME)

    path = Path(image_path)
    with Image.open(path).convert("RGB") as img:
        inputs = _BLIP_PROCESSOR(img, return_tensors="pt")
        output_ids = _BLIP_MODEL.generate(**inputs, max_new_tokens=32)
        caption = _BLIP_PROCESSOR.decode(output_ids[0], skip_special_tokens=True)
        return caption.strip()


def extract_image_text(
    image_path: str | Path, *, use_ocr: bool = True, use_caption: bool = False
) -> ImageTextRecord:
    """
    Extract text from an image via OCR and/or captioning.

    Args:
        image_path: Path to image file
        use_ocr: Whether to extract text via OCR
        use_caption: Whether to generate a caption

    Returns:
        `ImageTextRecord` with extracted text and metadata.

    Notes:
        If `use_ocr=True` but `pytesseract` (or its system dependency) is not
        installed, OCR is skipped and `ocr_text` will be `None`.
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


def iter_image_files(
    root: str | Path, *, extensions: list[str] | None = None
) -> Iterable[Path]:
    """
    Iterate over image files in a directory.

    Args:
        root: Root directory to search
        extensions: File extensions to include (default: common image formats)

    Yields:
        Path objects for each image file
    """
    if extensions is None:
        extensions = [
            ".jpg",
            ".jpeg",
            ".png",
            ".gif",
            ".bmp",
            ".tiff",
            ".webp",
        ]

    root_path = Path(root)
    for ext in extensions:
        for path in root_path.rglob(f"*{ext}"):
            # Skip common ignore patterns
            if any(
                part.startswith(".")
                or part
                in {
                    "__pycache__",
                    "node_modules",
                    "build",
                    "dist",
                    "target",
                    "venv",
                    ".venv",
                    "__MACOSX",
                }
                for part in path.parts
            ):
                continue
            if path.name.startswith("._"):
                continue
            yield path


def image_to_base64(image_path: str | Path) -> str:
    """
    Convert image to base64-encoded string.

    Useful for embedding images in JSON or API requests.

    Args:
        image_path: Path to image file

    Returns:
        Base64-encoded image data
    """
    if Image is None:
        raise ImportError("PIL (Pillow) is required. Install with: pip install Pillow")

    path = Path(image_path)
    with Image.open(path) as img:
        buffer = io.BytesIO()
        # Convert RGBA to RGB if needed
        if img.mode in ("RGBA", "LA", "P"):
            rgb_img = Image.new("RGB", img.size, (255, 255, 255))
            rgb_img.paste(img, mask=img.split()[-1] if img.mode == "RGBA" else None)
            rgb_img.save(buffer, format="JPEG")
        else:
            img.save(buffer, format=img.format or "JPEG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
