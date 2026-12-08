"""RapidOCR (PP-OCRv5_mobile Korean ONNX) CPU-Only Detector with Auto-Rotation.

Strictly loads pre-staged local ONNX models (no network download at runtime),
verifies CPUExecutionProvider on underlying ONNX sessions (SEC-002), and runs
3-step rotation safety (0 deg fast pass -> 90/180/270 deg retry if low confidence).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from core.security.cpu_guard import verify_cv2_cpu_only, verify_ort_cpu_only


@dataclass(slots=True)
class OCRLine:
    text: str
    score: float
    polygon: list[tuple[float, float]]   # Always in canonical 0-deg IMAGE_PX coordinates
    rotation_deg: int = 0


def _inverse_rotate_polygon(
    poly: list[tuple[float, float]],
    angle_deg: int,
    orig_w: int,
    orig_h: int,
) -> list[tuple[float, float]]:
    """Map polygon coordinates from rotated image back to canonical (orig_w, orig_h) space."""
    if angle_deg == 0:
        return [(float(x), float(y)) for x, y in poly]
    if angle_deg == 90:
        # cv2.ROTATE_90_CLOCKWISE inverse: (x, y) = (y', orig_h - 1 - x')
        return [(float(y), float(orig_h - 1 - x)) for x, y in poly]
    if angle_deg == 180:
        return [(float(orig_w - 1 - x), float(orig_h - 1 - y)) for x, y in poly]
    if angle_deg == 270:
        # cv2.ROTATE_90_COUNTERCLOCKWISE inverse: (x, y) = (orig_w - 1 - y', x')
        return [(float(orig_w - 1 - y), float(x)) for x, y in poly]
    raise ValueError(f"Unsupported rotation angle: {angle_deg}")


class RapidOCRDetector:
    def __init__(
        self,
        det_model_path: Path,
        rec_model_path: Path,
        *,
        num_threads: int = 4,
        low_memory: bool = False,
        min_avg_score: float = 0.78,
        min_chars: int = 8,
    ) -> None:
        if not det_model_path.is_file():
            raise FileNotFoundError(f"Missing local OCR det model: {det_model_path}")
        if not rec_model_path.is_file():
            raise FileNotFoundError(f"Missing local OCR rec model: {rec_model_path}")

        verify_cv2_cpu_only(num_threads=min(2, num_threads))
        from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR

        self.min_avg_score = min_avg_score
        self.min_chars = min_chars
        self.engine = RapidOCR(
            params={
                "Global.use_det": True,
                "Global.use_cls": False,
                "Global.use_rec": True,
                "Global.log_level": "error",
                "EngineConfig.onnxruntime.intra_op_num_threads": max(1, int(num_threads)),
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                # Variable-shape OCR tensors fragment ORT CPU arena; disable arena to prevent RAM bloat
                "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
                "EngineConfig.onnxruntime.use_cuda": False,
                "EngineConfig.onnxruntime.use_dml": False,
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.ocr_version": OCRVersion.PPOCRV5,
                "Det.model_type": ModelType.MOBILE,
                "Det.model_path": str(det_model_path.resolve()),
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.lang_type": LangRec.KOREAN,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.model_path": str(rec_model_path.resolve()),
            }
        )
        self._verify_sessions_cpu_only()

    def _verify_sessions_cpu_only(self) -> None:
        for attr in ("text_det", "text_rec"):
            sub = getattr(self.engine, attr, None)
            if sub is not None and hasattr(sub, "session"):
                ort_sess = getattr(sub.session, "session", None)
                if ort_sess is not None:
                    verify_ort_cpu_only(ort_sess)

    def _run_raw(self, img_bgr: np.ndarray) -> tuple[list[tuple[list[tuple[float, float]], str, float]], float, int]:
        res = self.engine(img_bgr, use_cls=False)
        if res is None or not getattr(res, "txts", None):
            return [], 0.0, 0
        boxes = res.boxes
        txts = res.txts
        scores = res.scores
        parsed: list[tuple[list[tuple[float, float]], str, float]] = []
        total_chars = 0
        score_sum = 0.0
        for box, txt, sc in zip(boxes, txts, scores):
            s_txt = str(txt)
            f_sc = float(sc)
            poly = [(float(pt[0]), float(pt[1])) for pt in box]
            parsed.append((poly, s_txt, f_sc))
            total_chars += len(s_txt.strip())
            score_sum += f_sc
        avg_score = score_sum / max(1, len(parsed))
        return parsed, avg_score, total_chars

    @staticmethod
    def _orientation_quality(parsed: list[tuple[list[tuple[float, float]], str, float]], avg_score: float) -> tuple[float, bool]:
        """Compute orientation quality combining valid Korean/alnum count, score, and horizontal box ratio."""
        if not parsed:
            return 0.0, False
        decor_chars = set("=|_+*[]{}<>~•·—–,;'\"`")
        horiz_count = 0
        valid_chars = 0
        total_chars = 0
        for poly, txt, _sc in parsed:
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            bw = max(xs) - min(xs)
            bh = max(ys) - min(ys)
            if bw >= bh * 0.9:
                horiz_count += 1
            for ch in txt:
                if ch.isspace() or ch in decor_chars:
                    continue
                total_chars += 1
                if ("가" <= ch <= "힣") or ch.isalnum() or ch in "-.:/@()":
                    valid_chars += 1
        horiz_ratio = horiz_count / len(parsed)
        valid_ratio = valid_chars / max(1, total_chars)
        is_well_oriented = horiz_ratio >= 0.6 and valid_ratio >= 0.80 and avg_score >= 0.78
        quality = avg_score * min(valid_chars, 80) * (1.0 if horiz_ratio >= 0.6 else 0.25) * valid_ratio
        return quality, is_well_oriented

    def detect(self, img_bgr: np.ndarray, allow_rotation_retry: bool = True) -> tuple[list[OCRLine], int]:
        """Run OCR on BGR image with automatic 90/180/270 deg retry on low confidence or vertical boxes."""
        orig_h, orig_w = img_bgr.shape[:2]

        best_angle = 0
        best_parsed, best_avg, best_chars = self._run_raw(img_bgr)
        best_quality, is_oriented = self._orientation_quality(best_parsed, best_avg)

        need_retry = (
            allow_rotation_retry
            and (best_avg < self.min_avg_score or best_chars < self.min_chars or not is_oriented)
        )

        if need_retry:
            rot_map = (
                (90, cv2.ROTATE_90_CLOCKWISE),
                (180, cv2.ROTATE_180),
                (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
            )
            for angle, rot_code in rot_map:
                rotated = cv2.rotate(img_bgr, rot_code)
                parsed, avg_sc, n_chars = self._run_raw(rotated)
                quality, _ = self._orientation_quality(parsed, avg_sc)
                if quality > best_quality * 1.15 and n_chars >= 3:
                    best_angle = angle
                    best_parsed = parsed
                    best_avg = avg_sc
                    best_chars = n_chars
                    best_quality = quality

        lines: list[OCRLine] = []
        for poly, txt, sc in best_parsed:
            canon_poly = _inverse_rotate_polygon(poly, best_angle, orig_w, orig_h)
            lines.append(OCRLine(text=txt, score=sc, polygon=canon_poly, rotation_deg=best_angle))

        return lines, best_angle
