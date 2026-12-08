"""Pure-CPU ONNX Runtime D-FINE-N 4-Class Visual PII Detector (PKG-001 & SEC-002 Compliant).

Classes:
  0: STAMP          (Korean red personal/corporate seals)
  1: SIGNATURE      (Handwritten Korean/English signatures)
  2: ID_CARD        (RRN Card, Driver's License, Passport bio page)
  3: LICENSE_PLATE  (Korean vehicle license plates)

Zero PyTorch / Transformers dependency at deploy runtime.
Uses exact RTDetr/DFine preprocessing (RGB 640x640, 0..1 float32, do_normalize=False)
and focal-loss sigmoid post-processing with CPUExecutionProvider enforcement.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

from core.security.cpu_guard import create_cpu_session_options, verify_ort_cpu_only

DEFAULT_ID2LABEL: dict[int, str] = {
    0: "STAMP",
    1: "SIGNATURE",
    2: "ID_CARD",
    3: "LICENSE_PLATE",
}

DEFAULT_CLASS_THRESHOLDS: dict[str, float] = {
    "STAMP": 0.48,
    "SIGNATURE": 0.48,
    "ID_CARD": 0.50,
    "LICENSE_PLATE": 0.45,
}


@dataclass(slots=True)
class VisualPIIBox:
    entity_type: str
    x1: float
    y1: float
    x2: float
    y2: float
    score: float


def _iou(a: VisualPIIBox, b: VisualPIIBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    ab = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    return inter / max(1e-6, aa + ab - inter)


def _classwise_nms(boxes: list[VisualPIIBox], iou_thresh: float = 0.55) -> list[VisualPIIBox]:
    if len(boxes) <= 1:
        return boxes
    ordered = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: list[VisualPIIBox] = []
    for cand in ordered:
        if any(k.entity_type == cand.entity_type and _iou(cand, k) >= iou_thresh for k in kept):
            continue
        kept.append(cand)
    return kept


class DFineVisualDetector:
    """CPU-only ONNX Runtime wrapper for 4-class D-FINE-N visual PII detection."""

    def __init__(
        self,
        model_path: Path,
        *,
        label_map_path: Optional[Path] = None,
        class_thresholds: Optional[dict[str, float]] = None,
        enabled_classes: Optional[set[str]] = None,
        input_size: int = 640,
        num_threads: int = 4,
        low_memory: bool = True,
        nms_iou: float = 0.55,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing D-FINE-N ONNX model: {model_path}")

        # Always keep low_memory=True (enable_cpu_mem_arena=False) so peak RAM stays tight
        opts = create_cpu_session_options(num_threads=num_threads, low_memory=True)
        self.session = ort.InferenceSession(
            str(model_path.resolve()),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        verify_ort_cpu_only(self.session)
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = int(input_size)
        self.nms_iou = float(nms_iou)

        if label_map_path is not None and label_map_path.is_file():
            raw = json.loads(label_map_path.read_text(encoding="utf-8"))
            self.id2label = {int(k): str(v) for k, v in raw.items()}
        else:
            self.id2label = dict(DEFAULT_ID2LABEL)

        self.class_thresholds = dict(DEFAULT_CLASS_THRESHOLDS)
        if class_thresholds:
            for k, v in class_thresholds.items():
                self.class_thresholds[str(k)] = float(v)

        self.enabled_classes = set(enabled_classes) if enabled_classes is not None else set(self.id2label.values())

    def preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        """Resize BGR -> RGB 640x640 float32 [0, 1] NCHW (matching RTDetrImageProcessor)."""
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        arr = (resized.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None, ...]
        return np.ascontiguousarray(arr)

    def detect(
        self,
        img_bgr: np.ndarray,
        *,
        threshold_override: Optional[float] = None,
    ) -> list[VisualPIIBox]:
        h, w = img_bgr.shape[:2]
        if h < 16 or w < 16:
            return []

        inp = self.preprocess(img_bgr)
        logits, pred_boxes = self.session.run(None, {self.input_name: inp})
        # logits: (1, Q, C), pred_boxes: (1, Q, 4) in normalized [cx, cy, bw, bh]
        logits = logits[0]
        boxes_cxcywh = pred_boxes[0]

        # Focal-loss sigmoid scores
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        num_queries, num_classes = scores.shape

        # Top-K across (Q * C) matching HF RTDetrImageProcessor.post_process_object_detection
        flat_scores = scores.reshape(-1)
        min_thr = (
            float(threshold_override)
            if threshold_override is not None
            else min(self.class_thresholds.values(), default=0.45)
        )
        cand_idx = np.where(flat_scores >= min_thr)[0]
        if len(cand_idx) == 0:
            return []
        if len(cand_idx) > num_queries:
            order = np.argsort(flat_scores[cand_idx])[::-1][:num_queries]
            cand_idx = cand_idx[order]

        results: list[VisualPIIBox] = []
        for idx in cand_idx:
            score = float(flat_scores[idx])
            cls_id = int(idx % num_classes)
            q_id = int(idx // num_classes)
            label = self.id2label.get(cls_id)
            if label is None or label not in self.enabled_classes:
                continue
            thr = float(threshold_override) if threshold_override is not None else self.class_thresholds.get(label, 0.50)
            if score < thr:
                continue

            cx, cy, bw, bh = boxes_cxcywh[q_id]
            x1 = float(np.clip((cx - 0.5 * bw) * w, 0.0, w))
            y1 = float(np.clip((cy - 0.5 * bh) * h, 0.0, h))
            x2 = float(np.clip((cx + 0.5 * bw) * w, 0.0, w))
            y2 = float(np.clip((cy + 0.5 * bh) * h, 0.0, h))
            if (x2 - x1) < 8.0 or (y2 - y1) < 8.0:
                continue

            results.append(VisualPIIBox(entity_type=label, x1=x1, y1=y1, x2=x2, y2=y2, score=score))

        return _classwise_nms(results, iou_thresh=self.nms_iou)
