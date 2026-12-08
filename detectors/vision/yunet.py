"""OpenCV YuNet CPU-Only Face Detector with Full-Image + 2x2 (15% Overlap) Tiling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.security.cpu_guard import verify_cv2_cpu_only


@dataclass(slots=True)
class FaceBox:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float


def _iou(a: FaceBox, b: FaceBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    return inter / max(1e-6, area_a + area_b - inter)


def _nms_merge(boxes: list[FaceBox], iou_thresh: float = 0.35) -> list[FaceBox]:
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: list[FaceBox] = []
    for cand in ordered:
        if any(_iou(cand, k) >= iou_thresh for k in kept):
            continue
        kept.append(cand)
    return kept


class YuNetFaceDetector:
    def __init__(
        self,
        model_path: Path,
        *,
        score_threshold: float = 0.65,
        nms_threshold: float = 0.30,
        tile_overlap: float = 0.15,
        num_threads: int = 2,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing YuNet ONNX model: {model_path}")
        verify_cv2_cpu_only(num_threads=num_threads)
        self.model_path = str(model_path.resolve())
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.tile_overlap = float(tile_overlap)
        self._detector = cv2.FaceDetectorYN.create(
            self.model_path,
            "",
            (320, 320),
            self.score_threshold,
            self.nms_threshold,
            5000,
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )

    def _detect_single(self, img_bgr: np.ndarray, max_side: int = 1280) -> list[FaceBox]:
        h, w = img_bgr.shape[:2]
        if h < 16 or w < 16:
            return []
        scale = 1.0
        inp = img_bgr
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            inp = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        ih, iw = inp.shape[:2]
        self._detector.setInputSize((iw, ih))
        _, faces = self._detector.detect(inp)
        if faces is None or len(faces) == 0:
            return []

        inv = 1.0 / scale
        out: list[FaceBox] = []
        for row in faces:
            x, y, bw, bh = float(row[0]) * inv, float(row[1]) * inv, float(row[2]) * inv, float(row[3]) * inv
            score = float(row[14])
            if bw <= 2.0 or bh <= 2.0:
                continue
            out.append(
                FaceBox(
                    x1=max(0.0, x),
                    y1=max(0.0, y),
                    x2=min(float(w), x + bw),
                    y2=min(float(h), y + bh),
                    score=score,
                )
            )
        return out

    def detect(self, img_bgr: np.ndarray, enable_tiling: bool = True) -> list[FaceBox]:
        """Run full-image pass + 2x2 overlapping tile pass for small/distant faces."""
        h, w = img_bgr.shape[:2]
        all_boxes = self._detect_single(img_bgr)

        if enable_tiling and max(h, w) >= 640:
            ov = self.tile_overlap
            tile_w = int(w * (0.5 + ov / 2.0))
            tile_h = int(h * (0.5 + ov / 2.0))
            xs = (0, max(0, w - tile_w))
            ys = (0, max(0, h - tile_h))
            for ty in ys:
                for tx in xs:
                    crop = img_bgr[ty: min(h, ty + tile_h), tx: min(w, tx + tile_w)]
                    for fb in self._detect_single(crop):
                        all_boxes.append(
                            FaceBox(
                                x1=fb.x1 + tx,
                                y1=fb.y1 + ty,
                                x2=fb.x2 + tx,
                                y2=fb.y2 + ty,
                                score=fb.score,
                            )
                        )

        return _nms_merge(all_boxes, iou_thresh=0.35)
