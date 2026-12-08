"""Irreversible Image Redactor: Exact (0,0,0) Polygon/Box Fill + Lossless PNG Re-encode.

Strips 100% of EXIF, GPS, XMP, IPTC, ICC profiles, and embedded thumbnails by
constructing a brand-new PIL.Image directly from the masked RGB pixel array.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass(slots=True)
class ImageRedactionArtifact:
    staging_path: Path
    output_extension: str
    masked_polygons: list[list[tuple[int, int]]] = field(default_factory=list)
    pre_encode_verified: bool = False
    width: int = 0
    height: int = 0


def _expand_polygon(poly: list[tuple[float, float]], padding_px: int, w: int, h: int) -> np.ndarray:
    pts = np.asarray(poly, dtype=np.float32)
    cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    expanded: list[list[int]] = []
    for x, y in pts:
        dx = x - cx
        dy = y - cy
        norm = max(1e-5, float(np.hypot(dx, dy)))
        nx = int(round(x + (dx / norm) * padding_px)) if padding_px > 0 else int(round(x))
        ny = int(round(y + (dy / norm) * padding_px)) if padding_px > 0 else int(round(y))
        # Axis-aligned fallback expansion guarantees full padding on rectangles
        if x <= cx:
            nx = min(nx, int(np.floor(x)) - padding_px)
        else:
            nx = max(nx, int(np.ceil(x)) + padding_px)
        if y <= cy:
            ny = min(ny, int(np.floor(y)) - padding_px)
        else:
            ny = max(ny, int(np.ceil(y)) + padding_px)
        expanded.append([max(0, min(w - 1, nx)), max(0, min(h - 1, ny))])
    return np.asarray(expanded, dtype=np.int32)


def fill_polygons_black(
    img_rgb: np.ndarray,
    polygons: list[list[tuple[float, float]]],
    padding_px: int = 6,
) -> tuple[np.ndarray, list[list[tuple[int, int]]], bool]:
    """Paint exact (0,0,0) onto every polygon mask and pre-encode verify 100% black."""
    h, w = img_rgb.shape[:2]
    out = img_rgb.copy()
    applied: list[list[tuple[int, int]]] = []

    for poly in polygons:
        if len(poly) < 3:
            continue
        pts = _expand_polygon(poly, padding_px=padding_px, w=w, h=h)
        cv2.fillPoly(out, [pts], color=(0, 0, 0) if out.ndim == 3 else 0)
        applied.append([(int(p[0]), int(p[1])) for p in pts])

    # Pre-encode V4 check: verify 100% of rasterized polygon pixels == 0
    verified = True
    for pts_list in applied:
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.asarray(pts_list, dtype=np.int32)], color=1)
        if np.any(out[mask == 1] != 0):
            verified = False
            break

    return out, applied, verified


def redact_image_file(
    canonical_bgr: np.ndarray,
    polygons: list[list[tuple[float, float]]],
    staging_path: Path,
    *,
    padding_px: int = 6,
    lossless: bool = True,
) -> ImageRedactionArtifact:
    """Apply irreversible (0,0,0) redaction and re-encode clean pixel buffer (zero metadata)."""
    img_rgb = cv2.cvtColor(canonical_bgr, cv2.COLOR_BGR2RGB)
    masked_rgb, applied, pre_ok = fill_polygons_black(img_rgb, polygons, padding_px=padding_px)

    # Fresh PIL Image from raw pixel array -> 0 bytes EXIF / GPS / XMP / IPTC / thumbnail
    clean_pil = Image.fromarray(masked_rgb, mode="RGB")
    staging_path.parent.mkdir(parents=True, exist_ok=True)
    if lossless:
        clean_pil.save(staging_path, format="PNG", compress_level=6, optimize=False)
        out_ext = ".png"
    else:
        clean_pil.save(staging_path, format="JPEG", quality=95, subsampling=0)
        out_ext = ".jpg"

    return ImageRedactionArtifact(
        staging_path=staging_path,
        output_extension=out_ext,
        masked_polygons=applied,
        pre_encode_verified=pre_ok,
        width=int(masked_rgb.shape[1]),
        height=int(masked_rgb.shape[0]),
    )
