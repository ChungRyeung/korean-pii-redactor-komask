"""LocalPII v1.2 Document IR: Interval-based SpanMapping + GeometryStore.

Avoids per-character Pydantic object explosion by storing contiguous intervals
in SpanMapping (bisect O(log K) reverse lookup) and compact float32 bounding
boxes / polygons inside GeometryStore.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field


class SourceSpan(BaseModel):
    source_id: str
    part_path: Optional[str] = None
    node_id: Optional[str] = None
    raw_start: int
    raw_end: int
    geom_id: Optional[int] = None
    polygon: Optional[list[tuple[float, float]]] = None
    coordinate_space: Literal["PDF_PT", "IMAGE_PX", "TILE_PX", "TEXT_ONLY"] = "TEXT_ONLY"
    transform_id: Optional[str] = None
    image_frame: Optional[int] = None


class SpanMapping(BaseModel):
    """Contiguous interval [norm_start, norm_end) in normalized_text -> source spans."""

    norm_start: int
    norm_end: int
    sources: list[SourceSpan]


class TransformRecord(BaseModel):
    """Stores inverse coordinate transform metadata (rotation, EXIF, tiling, PDF->PX)."""

    transform_id: str
    kind: Literal["IDENTITY", "ROTATION", "TILE", "PDF_TO_PX"] = "IDENTITY"
    angle_deg: int = 0
    src_width: int = 0
    src_height: int = 0
    offset_x: float = 0.0
    offset_y: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0


@dataclass(slots=True)
class GeometryStore:
    """Compact float32 storage for per-page bounding boxes (x1, y1, x2, y2) and polygons."""

    _boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    _polygons: dict[int, list[tuple[float, float]]] = field(default_factory=dict)

    def add_box(self, x1: float, y1: float, x2: float, y2: float) -> int:
        geom_id = len(self._boxes)
        self._boxes.append((float(x1), float(y1), float(x2), float(y2)))
        return geom_id

    def add_polygon(self, polygon: list[tuple[float, float]]) -> int:
        xs = [p[0] for p in polygon]
        ys = [p[1] for p in polygon]
        geom_id = self.add_box(min(xs), min(ys), max(xs), max(ys))
        self._polygons[geom_id] = [(float(x), float(y)) for x, y in polygon]
        return geom_id

    def get_box(self, geom_id: int) -> tuple[float, float, float, float]:
        return self._boxes[geom_id]

    def get_polygon(self, geom_id: int) -> list[tuple[float, float]]:
        if geom_id in self._polygons:
            return self._polygons[geom_id]
        x1, y1, x2, y2 = self._boxes[geom_id]
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]

    def to_numpy(self) -> np.ndarray:
        if not self._boxes:
            return np.zeros((0, 4), dtype=np.float32)
        return np.asarray(self._boxes, dtype=np.float32)

    def __len__(self) -> int:
        return len(self._boxes)


class TextSegment(BaseModel):
    segment_id: str
    source_type: Literal["PDF_TEXT", "OCR", "DOCX_XML", "XLSX_CELL", "HWPX_XML", "EMBEDDED_IMG", "QR_TEXT"]
    page: int = 1
    raw_text: str
    normalized_text: str
    norm_to_source_spans: list[SpanMapping] = Field(default_factory=list)
    fallback_line_polygon: Optional[list[tuple[float, float]]] = None
    char_geom_ids: Optional[list[Optional[int]]] = None

    def resolve_range(self, start: int, end: int) -> list[SourceSpan]:
        """Resolve [start, end) in normalized_text to clipped SourceSpans in O(log K)."""
        if not self.norm_to_source_spans or start >= end:
            return []
        starts = [m.norm_start for m in self.norm_to_source_spans]
        idx = max(0, bisect_right(starts, start) - 1)
        resolved: list[SourceSpan] = []
        n = len(self.norm_to_source_spans)
        while idx < n:
            mapping = self.norm_to_source_spans[idx]
            if mapping.norm_start >= end:
                break
            if mapping.norm_end > start:
                ov_start = max(start, mapping.norm_start)
                ov_end = min(end, mapping.norm_end)
                norm_len = mapping.norm_end - mapping.norm_start
                for sp in mapping.sources:
                    raw_len = sp.raw_end - sp.raw_start
                    if norm_len == raw_len and norm_len > 0:
                        clipped_start = sp.raw_start + (ov_start - mapping.norm_start)
                        clipped_end = sp.raw_start + (ov_end - mapping.norm_start)
                        resolved.append(
                            sp.model_copy(update={"raw_start": clipped_start, "raw_end": clipped_end})
                        )
                    else:
                        resolved.append(sp)
            idx += 1
        return resolved


class PIICandidate(BaseModel):
    entity_type: str
    risk_tier: Literal["TIER_1", "TIER_2", "TIER_3", "VISUAL"]
    segment_id: Optional[str] = None
    page: int = 1
    norm_start: Optional[int] = None
    norm_end: Optional[int] = None
    matched_text: Optional[str] = None            # In-memory ONLY for V1 validation; NEVER logged/serialized to audit
    resolved_spans: list[SourceSpan] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    context_mode: Literal["DUAL_ANCHOR", "CLASSIFIER", "NONE"] = "NONE"
    context_pos: Optional[float] = None
    context_neg: Optional[float] = None
    context_margin: Optional[float] = None
    detectors: list[str]
    is_ocr_fallback_only: bool = False
    hard_positive: bool = False
    has_conflicting_keywords: bool = False
    eligible_for_ignore: bool = False
    inference_error: bool = False
    decision: Literal["REDACT", "REVIEW", "IGNORE", "BLOCK"] = "REVIEW"


@dataclass(slots=True)
class DocumentIR:
    """In-memory intermediate representation passed between Vision/Parse and NLP/Redaction."""

    file_id: str
    source_format: Literal["PDF", "IMAGE"]
    input_sha256: str
    page_count: int = 1
    segments: list[TextSegment] = field(default_factory=list)
    visual_candidates: list[PIICandidate] = field(default_factory=list)
    geometry: GeometryStore = field(default_factory=GeometryStore)
    transforms: dict[str, TransformRecord] = field(default_factory=dict)
    page_sizes_pt: dict[int, tuple[float, float]] = field(default_factory=dict)
    page_cropboxes_pt: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)
    page_rotations: dict[int, int] = field(default_factory=dict)
    page_has_off_crop_text: set[int] = field(default_factory=set)
    page_is_scanned: dict[int, bool] = field(default_factory=dict)
    page_native_dpi: dict[int, int] = field(default_factory=dict)
    escalate_to_high_security: bool = False
    escalation_reasons: list[str] = field(default_factory=list)
    removed_hidden_items: list[str] = field(default_factory=list)
