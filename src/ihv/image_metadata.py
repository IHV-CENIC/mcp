"""Read normalized image metadata through the optional Pillow backend.

The image text owner uses this module as the single Pillow availability and source-metadata
boundary. It validates source existence before opening a file so indexing failures retain a
clear path-specific contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from PIL import Image as _PIL_IMAGE
except ImportError:
    _PIL_IMAGE = None  # type: ignore[assignment]

_PILLOW_ERROR = (
    "PIL (Pillow) is required for image processing. Install with: pip install Pillow"
)


@dataclass(frozen=True)
class ImageMetadata:
    """Describe the dimensions and encoding of one image source.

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
    format: str
    mode: str


def require_pillow() -> Any:
    """Return the Pillow image module required by image extraction owners.

    Returns:
        The imported Pillow ``Image`` module.

    Raises:
        ImportError: If Pillow is unavailable in the current runtime.
    """

    if _PIL_IMAGE is None:
        raise ImportError(_PILLOW_ERROR)
    return _PIL_IMAGE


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

    image_backend = require_pillow()
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    with image_backend.open(path) as image:
        return ImageMetadata(
            source_path=path.as_posix(),
            width=image.width,
            height=image.height,
            format=image.format or "unknown",
            mode=image.mode,
        )


__all__ = ["ImageMetadata", "extract_image_metadata", "require_pillow"]
