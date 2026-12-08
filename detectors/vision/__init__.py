"""Visual PII detectors: OpenCV YuNet (FACE), zxing-cpp (QR_BARCODE), D-FINE-N (4-Class)."""

from __future__ import annotations

__all__ = [
    "BarcodeDetector",
    "BarcodeHit",
    "DFineVisualDetector",
    "FaceBox",
    "VisualPIIBox",
    "YuNetFaceDetector",
]


def __getattr__(name: str):
    if name in ("BarcodeDetector", "BarcodeHit"):
        from . import barcode
        return getattr(barcode, name)
    if name in ("FaceBox", "YuNetFaceDetector"):
        from . import yunet
        return getattr(yunet, name)
    if name in ("DFineVisualDetector", "VisualPIIBox"):
        from . import dfine_detector
        return getattr(dfine_detector, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
