"""Safe Image Parser with Decompression Bomb Guard & Canonical EXIF Orientation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass(slots=True)
class LoadedImage:
    bgr: np.ndarray
    width: int
    height: int
    original_format: str
    had_exif: bool
    removed_meta_tags: list[str]


def load_image_canonical(path: Path, max_pixels: int = 80_000_000) -> LoadedImage:
    """Load JPG/PNG/TIFF safely with Decompression Bomb cap and EXIF pixel transpose."""
    Image.MAX_IMAGE_PIXELS = max_pixels

    removed_tags: list[str] = []
    with Image.open(path) as img:
        orig_fmt = (img.format or path.suffix.lstrip(".")).upper()
        w, h = img.size
        if w * h > max_pixels:
            raise ValueError(f"SEC-009 Decompression Bomb blocked: {w}x{h} > {max_pixels}")

        exif = img.getexif()
        had_exif = bool(exif and len(exif) > 0)
        if had_exif:
            removed_tags.append("EXIF")
            # GPSInfo tag ID is 34853 (0x8825)
            if 34853 in exif:
                removed_tags.append("EXIF_GPS")
        for key in ("xmp", "XML:com.adobe.xmp", "icc_profile", "photoshop", "iptc"):
            if key in img.info:
                removed_tags.append(key.upper())

        # Apply EXIF orientation directly to pixel matrix so output stays upright with EXIF stripped
        upright = ImageOps.exif_transpose(img)
        rgb = upright.convert("RGB")
        arr_rgb = np.asarray(rgb, dtype=np.uint8).copy()

    arr_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
    return LoadedImage(
        bgr=arr_bgr,
        width=int(arr_bgr.shape[1]),
        height=int(arr_bgr.shape[0]),
        original_format=orig_fmt,
        had_exif=had_exif,
        removed_meta_tags=sorted(set(removed_tags)),
    )
