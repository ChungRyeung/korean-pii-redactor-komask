"""QR Code & Barcode Detector using zxing-cpp (Apache-2.0) + OpenCV QR fallback."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import zxingcpp


@dataclass(slots=True)
class BarcodeHit:
    polygon: list[tuple[float, float]]
    text: str
    format_name: str
    decoded_ok: bool


class BarcodeDetector:
    def __init__(self) -> None:
        self._cv_qr = cv2.QRCodeDetector()

    def detect(self, img_bgr: np.ndarray) -> list[BarcodeHit]:
        hits: list[BarcodeHit] = []
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        for res in zxingcpp.read_barcodes(img_rgb):
            pos = res.position
            poly = [
                (float(pos.top_left.x), float(pos.top_left.y)),
                (float(pos.top_right.x), float(pos.top_right.y)),
                (float(pos.bottom_right.x), float(pos.bottom_right.y)),
                (float(pos.bottom_left.x), float(pos.bottom_left.y)),
            ]
            txt = res.text or ""
            hits.append(
                BarcodeHit(
                    polygon=poly,
                    text=txt,
                    format_name=str(res.format),
                    decoded_ok=bool(res.valid and txt),
                )
            )

        # Fallback: OpenCV QRCodeDetector catches occasional un-decoded QR boxes
        if not hits:
            ok, decoded_info, points, _ = self._cv_qr.detectAndDecodeMulti(img_bgr)
            if ok and points is not None:
                for idx, pts in enumerate(points):
                    poly = [(float(p[0]), float(p[1])) for p in pts]
                    txt = decoded_info[idx] if idx < len(decoded_info) else ""
                    hits.append(
                        BarcodeHit(
                            polygon=poly,
                            text=txt,
                            format_name="QRCode",
                            decoded_ok=bool(txt),
                        )
                    )

        return hits
