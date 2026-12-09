"""LocalPII v1.2 Rev.2 Orchestrator & Native Baseline E2E Pipeline.

Implements:
- State machine: QUEUED -> PRECHECK -> PARSING_VISION -> DETECTING_NLP -> REDACTING -> VALIDATING
                 -> (COMPLETED | REVIEW_REQUIRED | QUARANTINED | FAILED)
- Zero-PII AuditReport (never writes filenames, paths, or matched PII text to disk)
- Session-only in-memory file_id <-> path map (wiped on exit)
- Optional isolated worker process execution via Win32 Named Pipe + Windows Job Object
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import psutil
from pydantic import BaseModel, Field

from core.document_ir.models import DocumentIR, PIICandidate, SourceSpan
from core.policy.engine import (
    ContextEvidence,
    PolicyConfig,
    decide_candidate,
    merge_overlapping_candidates,
)
from core.security.cpu_guard import enforce_cpu_env, verify_cv2_cpu_only, verify_no_gpu_packages_loaded
from core.security.ephemeral import EphemeralStore
from core.security.manifest import sha256_file, verify_manifest
from core.security.socket_guard import validate_local_path
from detectors.dictionary.ko_dict import KOREAN_SURNAMES, NON_PERSON_STOPWORDS, scan_dictionary
from detectors.ner.koelectra_ner import KoElectraONNXNER
from detectors.ocr.rapid_ocr import RapidOCRDetector
from detectors.regex.ko_rules import scan_rule_based
from detectors.semantic.e5_native import NativeE5SemanticVerifier
from detectors.vision.barcode import BarcodeDetector
from detectors.vision.dfine_detector import DFineVisualDetector
from detectors.vision.yunet import YuNetFaceDetector
from parsers.image_parser import load_image_canonical
from parsers.normalizer import normalize_text_with_intervals
from parsers.pdf_parser import parse_pdf_to_ir
from redactors.image_redactor import redact_image_file
from redactors.pdf_redactor import redact_pdf_file
from validators.gate import run_v1_to_v7_validation

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


class AuditReport(BaseModel):
    """Zero-PII audit report (SEC-005): NEVER contains filenames, paths, or PII text."""

    job_id: str
    app_version: str = "1.2.2"
    policy_profile: str
    execution_mode: str
    file_id: str
    input_sha256: str
    output_sha256: Optional[str] = None
    final_status: Literal["COMPLETED", "REVIEW_REQUIRED", "QUARANTINED", "FAILED"]
    detected_counts_by_type: dict[str, int] = Field(default_factory=dict)
    review_counts: dict[str, int] = Field(default_factory=dict)
    removed_hidden_items: list[str] = Field(default_factory=list)
    validation_results: dict[str, str] = Field(default_factory=dict)
    failure_reasons: list[str] = Field(default_factory=list)
    duration_ms: int = 0
    peak_ram_mb: int = 0


@dataclass(slots=True)
class PipelineResult:
    audit: AuditReport
    candidates: list[PIICandidate] = field(default_factory=list)
    output_path: Optional[Path] = None
    staging_path: Optional[Path] = None
    state_history: list[str] = field(default_factory=list)


class LocalPIIPipeline:
    """Native (Zero Fine-Tuning) E2E Pipeline matching Phase 0 + Phase 1 Rev.2 spec."""

    def __init__(
        self,
        project_root: Path,
        *,
        execution_mode: Literal["STANDARD", "LOW_MEMORY"] = "STANDARD",
        num_threads: int = 4,
        enable_ocr: bool = True,
        enable_yunet: bool = True,
        enable_barcode: bool = True,
        enable_dfine: bool = True,
        enable_e5: bool = True,
        enable_ner: bool = True,
        enable_dictionary: bool = True,
        enable_track_b: bool = True,
        verify_signed_manifest: bool = False,
        require_enabled_models: bool = False,
        public_key_path: Optional[Path] = None,
        ephemeral_dir: Optional[Path] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.execution_mode = execution_mode
        self.low_memory = execution_mode == "LOW_MEMORY"
        self.num_threads = min(4, num_threads) if self.low_memory else num_threads

        enforce_cpu_env(num_threads=self.num_threads)
        verify_no_gpu_packages_loaded()
        verify_cv2_cpu_only(num_threads=min(2, self.num_threads))

        if verify_signed_manifest:
            pub_path = public_key_path or (self.project_root / "models" / "public_key.pem")
            verify_manifest(
                root_dir=self.project_root,
                manifest_path=self.project_root / "models" / "manifest.json",
                sig_path=self.project_root / "models" / "manifest.sig",
                public_key_pem=pub_path.read_bytes(),
            )

        self.cfg = PolicyConfig(
            policies_path=self.project_root / "configs" / "policies.yaml",
            thresholds_path=self.project_root / "configs" / "thresholds.yaml",
        )
        self.ephemeral = EphemeralStore(base_dir=ephemeral_dir)
        self.ephemeral.startup_sweep()

        # In-memory-only GUI/session mapping (never persisted to disk, SEC-005)
        self.session_file_map: dict[str, Path] = {}
        self._file_seq = 0

        self.enable_dictionary = enable_dictionary
        self.enable_track_b = enable_track_b

        vis_cfg = self.cfg.get_vision_thresholds()
        self.ocr: Optional[RapidOCRDetector] = None
        self.yunet: Optional[YuNetFaceDetector] = None
        self.barcode: Optional[BarcodeDetector] = BarcodeDetector() if enable_barcode else None
        self.dfine: Optional[DFineVisualDetector] = None
        self.e5: Optional[NativeE5SemanticVerifier] = None
        self.ner: Optional[KoElectraONNXNER] = None
        self.missing_models: list[str] = []

        if enable_ocr:
            det_p = self.project_root / "models" / "ocr" / "ch_PP-OCRv5_det_mobile.onnx"
            rec_p = self.project_root / "models" / "ocr" / "korean_PP-OCRv5_rec_mobile.onnx"
            if det_p.is_file() and rec_p.is_file():
                self.ocr = RapidOCRDetector(
                    det_model_path=det_p,
                    rec_model_path=rec_p,
                    num_threads=self.num_threads,
                    low_memory=self.low_memory,
                    min_avg_score=float(vis_cfg.get("ocr_min_avg_score_for_no_rotate", 0.65)),
                    min_chars=int(vis_cfg.get("ocr_min_chars_for_no_rotate", 8)),
                )
            else:
                self.missing_models.append("OCR (models/ocr/ch_PP-OCRv5_det_mobile.onnx & korean_PP-OCRv5_rec_mobile.onnx)")

        if enable_yunet:
            yunet_p = self.project_root / "models" / "vision" / "face_detection_yunet_2023mar.onnx"
            if yunet_p.is_file():
                self.yunet = YuNetFaceDetector(
                    model_path=yunet_p,
                    score_threshold=float(vis_cfg.get("yunet_score_threshold", 0.65)),
                    nms_threshold=float(vis_cfg.get("yunet_nms_threshold", 0.30)),
                    tile_overlap=float(vis_cfg.get("yunet_tile_overlap", 0.15)),
                    num_threads=min(2, self.num_threads),
                )
            else:
                self.missing_models.append("YuNet FACE (models/vision/face_detection_yunet_2023mar.onnx)")

        if enable_dfine:
            dfine_p = self.project_root / "models" / "vision" / "dfine_n_pii.onnx"
            dfine_lbl = self.project_root / "models" / "vision" / "dfine_label_map.json"
            if dfine_p.is_file():
                dfine_thr = vis_cfg.get("dfine_thresholds")
                dfine_cls = vis_cfg.get("dfine_enabled_classes")
                self.dfine = DFineVisualDetector(
                    model_path=dfine_p,
                    label_map_path=dfine_lbl if dfine_lbl.is_file() else None,
                    class_thresholds=dict(dfine_thr) if isinstance(dfine_thr, dict) else None,
                    enabled_classes=set(dfine_cls) if isinstance(dfine_cls, list) else None,
                    num_threads=self.num_threads,
                    low_memory=True,
                )
            else:
                self.missing_models.append("D-FINE-N Visual PII (models/vision/dfine_n_pii.onnx)")

        if enable_e5:
            e5_dir = self.project_root / "models" / "e5"
            e5_onnx = e5_dir / "model_int8.onnx"
            if not e5_onnx.is_file():
                e5_onnx = e5_dir / "model.onnx"
            tok_p = e5_dir / "tokenizer.json"
            anc_npy = e5_dir / "anchors.npy"
            anc_meta = e5_dir / "anchors_meta.json"
            if e5_onnx.is_file() and tok_p.is_file() and anc_npy.is_file() and anc_meta.is_file():
                self.e5 = NativeE5SemanticVerifier(
                    model_path=e5_onnx,
                    tokenizer_path=tok_p,
                    anchors_npy_path=anc_npy,
                    anchors_meta_path=anc_meta,
                    num_threads=self.num_threads,
                    low_memory=self.low_memory,
                )
            else:
                self.missing_models.append("E5 Context/Track-B (models/e5/model_int8.onnx & anchors.npy)")

        if enable_ner:
            ner_dir = self.project_root / "models" / "ner"
            ner_onnx = ner_dir / "koelectra_small_int8.onnx"
            if not ner_onnx.is_file():
                ner_onnx = ner_dir / "koelectra_fp32.onnx"
            ner_tok = ner_dir / "tokenizer.json"
            ner_lbl = ner_dir / "label_map.json"
            if ner_onnx.is_file() and ner_tok.is_file():
                self.ner = KoElectraONNXNER(
                    model_path=ner_onnx,
                    tokenizer_path=ner_tok,
                    label_map_path=ner_lbl if ner_lbl.is_file() else None,
                    num_threads=self.num_threads,
                    low_memory=self.low_memory,
                )
            else:
                self.missing_models.append("KoELECTRA NER (models/ner/koelectra_small_int8.onnx & tokenizer.json)")

        if self.missing_models:
            msg = (
                "LocalPIIPipeline missing enabled model files (falling back to remaining detectors/rules): "
                + "; ".join(self.missing_models)
                + ". Run `python scripts/stage_models.py` to stage models."
            )
            if require_enabled_models:
                raise FileNotFoundError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    def _next_file_id(self) -> str:
        self._file_seq += 1
        return f"file_{self._file_seq:04d}"

    def detect_nlp_on_ir(
        self,
        ir: DocumentIR,
        *,
        policy_profile: str = "STANDARD",
    ) -> list[PIICandidate]:
        """Run Pass 2 (Rules + Dictionary + Native E5 Track A/B + Policy Engine) on DocumentIR."""
        profile = self.cfg.get_profile(policy_profile)
        redact_partial = bool(profile.get("redact_partial_masked", True))
        redact_all_bc = bool(profile.get("redact_all_barcodes", False))
        track_b_action = str(profile.get("track_b_action", "REVIEW"))

        raw_candidates: list[PIICandidate] = []

        # 1. Rules + Dictionary per text segment
        for seg in ir.segments:
            is_ocr = seg.source_type == "OCR"
            rule_hits = scan_rule_based(
                seg.normalized_text,
                is_ocr_source=is_ocr,
                redact_partial_masked=redact_partial,
            )
            for rm in rule_hits:
                raw_candidates.append(
                    PIICandidate(
                        entity_type=rm.entity_type,
                        risk_tier=rm.risk_tier,  # type: ignore[arg-type]
                        segment_id=seg.segment_id,
                        page=seg.page,
                        norm_start=rm.start,
                        norm_end=rm.end,
                        matched_text=seg.normalized_text[rm.start: rm.end],
                        resolved_spans=seg.resolve_range(rm.start, rm.end),
                        confidence=rm.confidence,
                        detectors=rm.detectors,
                        is_ocr_fallback_only=rm.is_ocr_fallback_only,
                        hard_positive=rm.hard_positive,
                        has_conflicting_keywords=rm.has_conflicting_keywords,
                        eligible_for_ignore=rm.eligible_for_ignore,
                        decision="REVIEW",
                    )
                )

            if self.enable_dictionary:
                dict_hits = scan_dictionary(seg.normalized_text)
                for dm in dict_hits:
                    raw_candidates.append(
                        PIICandidate(
                            entity_type=dm.entity_type,
                            risk_tier=dm.risk_tier,  # type: ignore[arg-type]
                            segment_id=seg.segment_id,
                            page=seg.page,
                            norm_start=dm.start,
                            norm_end=dm.end,
                            matched_text=seg.normalized_text[dm.start: dm.end],
                            resolved_spans=seg.resolve_range(dm.start, dm.end),
                            confidence=dm.confidence,
                            detectors=dm.detectors,
                            hard_positive=dm.hard_positive,
                            eligible_for_ignore=dm.eligible_for_ignore,
                            decision="REVIEW",
                        )
                    )

            if self.ner is not None:
                ner_hits = self.ner.predict(seg.normalized_text)
                for nm in ner_hits:
                    matched = seg.normalized_text[nm.start: nm.end]
                    if nm.entity_type == "PERSON" and matched in NON_PERSON_STOPWORDS:
                        continue
                    is_t1 = nm.risk_tier == "TIER_1"
                    if is_t1:
                        is_ocr_fb = nm.confidence < 0.88
                        hard_pos = False
                        elig_ign = False
                    elif nm.entity_type == "PERSON":
                        is_ocr_fb = False
                        # Standard 2-3 char surname+name or 4 char compound-surname names auto hard_positive;
                        # non-surname words / 4+ char non-compound words route through E5 context (or REVIEW).
                        is_ko_surname = bool(matched) and (
                            (len(matched) <= 3 and matched[0] in KOREAN_SURNAMES)
                            or (len(matched) == 4 and matched.startswith(("남궁", "선우", "제갈", "황보", "사공", "독고", "서문")))
                        )
                        hard_pos = (nm.confidence >= 0.82) and is_ko_surname
                        elig_ign = not hard_pos
                    elif nm.entity_type == "ADDRESS":
                        is_ocr_fb = False
                        hard_pos = nm.confidence >= 0.82
                        elig_ign = not hard_pos
                    elif nm.entity_type in ("PHONE", "EMAIL", "VEHICLE_NO", "BIZ_NUM", "CORP_NUM"):
                        is_ocr_fb = False
                        # Regex handles clean formatted patterns with checksum/allowlist;
                        # NER-only catches route through Track A unless OCR-degraded high confidence.
                        hard_pos = is_ocr and (nm.confidence >= 0.90)
                        elig_ign = not hard_pos
                    else:
                        is_ocr_fb = False
                        hard_pos = False
                        elig_ign = True

                    raw_candidates.append(
                        PIICandidate(
                            entity_type=nm.entity_type,
                            risk_tier=nm.risk_tier,  # type: ignore[arg-type]
                            segment_id=seg.segment_id,
                            page=seg.page,
                            norm_start=nm.start,
                            norm_end=nm.end,
                            matched_text=matched,
                            resolved_spans=seg.resolve_range(nm.start, nm.end),
                            confidence=nm.confidence,
                            detectors=["NER_KOELECTRA"],
                            is_ocr_fallback_only=is_ocr_fb,
                            hard_positive=hard_pos,
                            eligible_for_ignore=elig_ign,
                            decision="REVIEW",
                        )
                    )

        # 2. Merge overlapping spans
        merged = merge_overlapping_candidates(raw_candidates, self.cfg)
        seg_map = {s.segment_id: s for s in ir.segments}
        # Track segments that contain non-ORG/TITLE identity PII so paired ORG/TITLE
        # are distinguished from standalone ORG/TITLE (policies.yaml org_standalone_action)
        segs_with_primary_pii = {
            c.segment_id
            for c in merged
            if c.segment_id is not None and c.entity_type not in ("ORG", "TITLE") and c.risk_tier in ("TIER_1", "TIER_2")
        }
        for cand in merged:
            if cand.segment_id in seg_map and cand.norm_start is not None and cand.norm_end is not None:
                seg_obj = seg_map[cand.segment_id]
                expected_txt = seg_obj.normalized_text[cand.norm_start: cand.norm_end]
                if cand.matched_text != expected_txt:
                    cand.matched_text = expected_txt
                    cand.resolved_spans = seg_obj.resolve_range(cand.norm_start, cand.norm_end)
            # Paired or multi-detector corroborated ORG/TITLE (not standalone!) -> auto REDACT
            if cand.entity_type in ("ORG", "TITLE") and not cand.hard_positive:
                multi_det = ("NER_KOELECTRA" in cand.detectors and "DICTIONARY" in cand.detectors)
                paired_high = (cand.segment_id in segs_with_primary_pii and cand.confidence >= 0.85)
                if multi_det or paired_high:
                    cand.hard_positive = True
                    cand.eligible_for_ignore = False

        # 3. Track A context verification (only on non-hard-positive Tier-2 or Tier-1 OCR fallback)
        track_a_indices: list[int] = []
        track_a_queries: list[tuple[str, str]] = []

        for idx, cand in enumerate(merged):
            if cand.risk_tier == "TIER_1" and not cand.is_ocr_fallback_only:
                continue
            if cand.hard_positive:
                continue
            if self.e5 is not None and cand.segment_id in seg_map and cand.norm_start is not None and cand.norm_end is not None:
                seg_txt = seg_map[cand.segment_id].normalized_text
                masked_ctx = self.e5.build_masked_context(seg_txt, cand.norm_start, cand.norm_end)
                track_a_indices.append(idx)
                track_a_queries.append((cand.entity_type, masked_ctx))

        evidences: dict[int, ContextEvidence] = {}
        if self.e5 is not None and track_a_queries:
            try:
                batch_evs = self.e5.score_track_a_batch(track_a_queries)
                for idx, ev in zip(track_a_indices, batch_evs):
                    evidences[idx] = ev
            except Exception:
                for idx in track_a_indices:
                    merged[idx].inference_error = True

        # 4. Run unified decision tree on all text candidates
        for idx, cand in enumerate(merged):
            ev = evidences.get(idx, ContextEvidence(mode="NONE"))
            cand.decision = decide_candidate(cand, ev, self.cfg, mode=policy_profile)

        # 5. Track B narrative sensitive sentences (6 categories)
        if self.e5 is not None and self.enable_track_b:
            tb_cfg = self.cfg.get_track_b_thresholds()
            for seg in ir.segments:
                if seg.source_type == "QR_TEXT":
                    continue
                tb_hits = self.e5.scan_track_b(
                    seg.normalized_text,
                    tau_pos=float(tb_cfg.get("tau_pos", 0.835)),
                    tau_neg=float(tb_cfg.get("tau_neg", 0.815)),
                    margin=float(tb_cfg.get("margin", 0.03)),
                    min_chars=int(tb_cfg.get("min_chars", 12)),
                    max_length=int(tb_cfg.get("max_length", 128)),
                )
                for th in tb_hits:
                    merged.append(
                        PIICandidate(
                            entity_type=th.category,
                            risk_tier="TIER_3",
                            segment_id=seg.segment_id,
                            page=seg.page,
                            norm_start=th.start,
                            norm_end=th.end,
                            matched_text=th.text,
                            resolved_spans=seg.resolve_range(th.start, th.end),
                            confidence=min(1.0, max(0.0, th.pos_score)),
                            context_mode="DUAL_ANCHOR",
                            context_pos=round(th.pos_score, 4),
                            context_neg=round(th.neg_score, 4),
                            context_margin=round(th.margin, 4),
                            detectors=["SEMANTIC_TRACK_B"],
                            decision="REDACT" if track_b_action == "REDACT" else "REVIEW",
                        )
                    )

        # 6. Integrate Visual candidates (FACE, QR_BARCODE, D-FINE 4-Class)
        qr_pii_seg_ids = {
            c.segment_id for c in merged if c.segment_id and "_qr_" in c.segment_id and c.decision in ("REDACT", "REVIEW")
        }

        def _poly_xyxy(cand: PIICandidate) -> Optional[tuple[float, float, float, float]]:
            if not cand.resolved_spans or not cand.resolved_spans[0].polygon:
                return None
            pts = cand.resolved_spans[0].polygon
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            return (min(xs), min(ys), max(xs), max(ys))

        def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
            inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            if inter <= 0.0:
                return 0.0
            aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
            ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
            return inter / max(1e-6, aa + ab - inter)

        # Deterministic ZXing QR/barcode polygons (prevents square QR patterns being misread as STAMP)
        qr_boxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
        for vc in ir.visual_candidates:
            if vc.entity_type == "QR_BARCODE":
                bb = _poly_xyxy(vc)
                if bb is not None:
                    qr_boxes_by_page.setdefault(vc.page, []).append(bb)

        for vc in ir.visual_candidates:
            vc_copy = vc.model_copy()
            if vc_copy.entity_type == "QR_BARCODE":
                if redact_all_bc:
                    vc_copy.decision = "REDACT"
                elif vc_copy.segment_id and vc_copy.segment_id in qr_pii_seg_ids:
                    vc_copy.decision = "REDACT"
                elif vc_copy.segment_id is None:
                    # Failed to decode QR -> conservative REDACT (STRICT) or REVIEW (STANDARD)
                    vc_copy.decision = "REDACT" if policy_profile == "STRICT" else "REVIEW"
                else:
                    # Decoded clean QR containing zero PII -> IGNORE
                    vc_copy.decision = "IGNORE"
            elif vc_copy.entity_type in ("STAMP", "SIGNATURE") and "VISION_DFINE" in vc_copy.detectors:
                bb = _poly_xyxy(vc_copy)
                if bb is not None and any(_box_iou(bb, qb) >= 0.40 for qb in qr_boxes_by_page.get(vc_copy.page, [])):
                    vc_copy.decision = "IGNORE"
            merged.append(vc_copy)

        return merged

    def process_file(
        self,
        input_path: Path,
        output_dir: Path,
        *,
        policy_profile: Literal["STANDARD", "STRICT"] = "STANDARD",
        auto_approve_reviews_for_benchmark: bool = False,
        job_id: Optional[str] = None,
    ) -> PipelineResult:
        """Run full E2E pipeline on a single PDF or Image file with V1~V7 Fail-Closed gate."""
        t0 = time.perf_counter()
        proc = psutil.Process(os.getpid())
        peak_ram_bytes = proc.memory_info().rss

        states = ["QUEUED"]
        file_id = self._next_file_id()
        jid = job_id or f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file_id}"

        try:
            src_path = validate_local_path(input_path)
            out_dir = validate_local_path(output_dir)
            self.session_file_map[file_id] = src_path
        except Exception as exc:
            audit = AuditReport(
                job_id=jid,
                policy_profile=policy_profile,
                execution_mode=self.execution_mode,
                file_id=file_id,
                input_sha256="BLOCKED_BEFORE_READ",
                final_status="QUARANTINED",
                failure_reasons=[f"PRECHECK_SECURITY_BLOCK: {type(exc).__name__}"],
                duration_ms=int((time.perf_counter() - t0) * 1000),
                peak_ram_mb=int(peak_ram_bytes / (1024 * 1024)),
            )
            return PipelineResult(audit=audit, state_history=states + ["PRECHECK", "QUARANTINED"])

        states.append("PRECHECK")
        if not src_path.is_file():
            raise FileNotFoundError(f"Input file not found: {src_path}")

        ext = src_path.suffix.lower()
        if ext == ".pdf":
            source_format: Literal["PDF", "IMAGE"] = "PDF"
        elif ext in IMAGE_EXTS:
            source_format = "IMAGE"
        else:
            audit = AuditReport(
                job_id=jid,
                policy_profile=policy_profile,
                execution_mode=self.execution_mode,
                file_id=file_id,
                input_sha256=sha256_file(src_path),
                final_status="QUARANTINED",
                failure_reasons=[f"UNSUPPORTED_EXTENSION_{ext}"],
                duration_ms=int((time.perf_counter() - t0) * 1000),
                peak_ram_mb=int(proc.memory_info().rss / (1024 * 1024)),
            )
            return PipelineResult(audit=audit, state_history=states + ["QUARANTINED"])

        profile = self.cfg.get_profile(policy_profile)
        padding_px = int(profile.get("padding_px", 6))
        v6_mode = str(profile.get("v6_mode", "ADAPTIVE"))
        pdf_mode = str(profile.get("pdf_mode", "HYBRID"))
        lossless_img = bool(profile.get("image_lossless", True))

        # --- Pass 1: PARSING_VISION ---
        states.append("PARSING_VISION")
        loaded_img = None
        if source_format == "PDF":
            ir = parse_pdf_to_ir(
                src_path,
                file_id=file_id,
                ocr_detector=self.ocr,
                face_detector=self.yunet,
                barcode_detector=self.barcode,
                visual_pii_detector=self.dfine,
            )
        else:
            loaded_img = load_image_canonical(src_path)
            ir = DocumentIR(
                file_id=file_id,
                source_format="IMAGE",
                input_sha256=sha256_file(src_path),
                page_count=1,
                removed_hidden_items=list(loaded_img.removed_meta_tags),
            )
            if self.ocr is not None:
                ocr_lines, _rot_deg = self.ocr.detect(loaded_img.bgr, allow_rotation_retry=True)
                for li, line in enumerate(ocr_lines):
                    if not line.text.strip():
                        continue
                    seg = normalize_text_with_intervals(
                        line.text,
                        segment_id=f"img_ocr_{li}",
                        source_id="img_0",
                        source_type="OCR",
                        page=1,
                        node_id=f"ocr/{li}",
                        coordinate_space="IMAGE_PX",
                        fallback_line_polygon=line.polygon,
                        join_broken_digit_lines=False,
                    )
                    ir.segments.append(seg)
            if self.yunet is not None:
                for fi, fb in enumerate(self.yunet.detect(loaded_img.bgr)):
                    poly = [(fb.x1, fb.y1), (fb.x2, fb.y1), (fb.x2, fb.y2), (fb.x1, fb.y2)]
                    gid = ir.geometry.add_polygon(poly)
                    ir.visual_candidates.append(
                        PIICandidate(
                            entity_type="FACE",
                            risk_tier="VISUAL",
                            page=1,
                            resolved_spans=[
                                SourceSpan(
                                    source_id=f"img_face_{fi}",
                                    raw_start=0,
                                    raw_end=0,
                                    geom_id=gid,
                                    polygon=poly,
                                    coordinate_space="IMAGE_PX",
                                )
                            ],
                            confidence=min(1.0, max(0.0, fb.score)),
                            detectors=["VISION_YUNET"],
                            hard_positive=True,
                            decision="REDACT",
                        )
                    )
            if self.barcode is not None:
                for bi, bh in enumerate(self.barcode.detect(loaded_img.bgr)):
                    gid = ir.geometry.add_polygon(bh.polygon)
                    if bh.decoded_ok and bh.text.strip():
                        qr_seg = normalize_text_with_intervals(
                            bh.text,
                            segment_id=f"img_qr_{bi}",
                            source_id=f"img_qr_{bi}",
                            source_type="QR_TEXT",
                            page=1,
                            coordinate_space="IMAGE_PX",
                            fallback_line_polygon=bh.polygon,
                            join_broken_digit_lines=False,
                        )
                        ir.segments.append(qr_seg)
                    ir.visual_candidates.append(
                        PIICandidate(
                            entity_type="QR_BARCODE",
                            risk_tier="VISUAL",
                            segment_id=f"img_qr_{bi}" if bh.decoded_ok else None,
                            page=1,
                            matched_text=bh.text if bh.decoded_ok else None,
                            resolved_spans=[
                                SourceSpan(
                                    source_id=f"img_qr_{bi}",
                                    raw_start=0,
                                    raw_end=len(bh.text),
                                    geom_id=gid,
                                    polygon=bh.polygon,
                                    coordinate_space="IMAGE_PX",
                                )
                            ],
                            confidence=0.95 if bh.decoded_ok else 0.70,
                            detectors=["VISION_ZXING"],
                            hard_positive=not bh.decoded_ok,
                            decision="REVIEW" if not bh.decoded_ok else "IGNORE",
                        )
                    )
            if self.dfine is not None:
                for vi, vb in enumerate(self.dfine.detect(loaded_img.bgr)):
                    poly = [(vb.x1, vb.y1), (vb.x2, vb.y1), (vb.x2, vb.y2), (vb.x1, vb.y2)]
                    gid = ir.geometry.add_polygon(poly)
                    ir.visual_candidates.append(
                        PIICandidate(
                            entity_type=vb.entity_type,
                            risk_tier="VISUAL",
                            page=1,
                            resolved_spans=[
                                SourceSpan(
                                    source_id=f"img_dfine_{vi}",
                                    raw_start=0,
                                    raw_end=0,
                                    geom_id=gid,
                                    polygon=poly,
                                    coordinate_space="IMAGE_PX",
                                )
                            ],
                            confidence=min(1.0, max(0.0, vb.score)),
                            detectors=["VISION_DFINE"],
                            hard_positive=True,
                            decision="REDACT",
                        )
                    )

        peak_ram_bytes = max(peak_ram_bytes, proc.memory_info().rss)

        # --- Pass 2: DETECTING_NLP ---
        states.append("DETECTING_NLP")
        candidates = self.detect_nlp_on_ir(ir, policy_profile=policy_profile)
        peak_ram_bytes = max(peak_ram_bytes, proc.memory_info().rss)

        initial_pending_reviews = sum(1 for c in candidates if c.decision == "REVIEW")
        approved_redact_reviews = 0
        if auto_approve_reviews_for_benchmark and initial_pending_reviews > 0:
            for c in candidates:
                if c.decision == "REVIEW":
                    c.decision = "REDACT"
                    approved_redact_reviews += 1

        pending_reviews = sum(1 for c in candidates if c.decision == "REVIEW")
        block_count = sum(1 for c in candidates if c.decision == "BLOCK")

        counts_by_type = dict(Counter(c.entity_type for c in candidates if c.decision in ("REDACT", "REVIEW")))

        if block_count > 0:
            audit = AuditReport(
                job_id=jid,
                policy_profile=policy_profile,
                execution_mode=self.execution_mode,
                file_id=file_id,
                input_sha256=ir.input_sha256,
                final_status="QUARANTINED",
                detected_counts_by_type=counts_by_type,
                review_counts={"pending": pending_reviews, "approved_redact": approved_redact_reviews, "approved_ignore": 0},
                removed_hidden_items=ir.removed_hidden_items,
                validation_results={"V7": "FAIL"},
                failure_reasons=["POLICY_BLOCK_FLAG_TRIGGERED"],
                duration_ms=int((time.perf_counter() - t0) * 1000),
                peak_ram_mb=int(peak_ram_bytes / (1024 * 1024)),
            )
            return PipelineResult(audit=audit, candidates=candidates, state_history=states + ["QUARANTINED"])

        # --- Pass 3: REDACTING (to ephemeral staging path, NEVER directly to user output) ---
        states.append("REDACTING")
        redact_list = [c for c in candidates if c.decision == "REDACT"]
        out_ext = ".pdf" if source_format == "PDF" else (".png" if lossless_img else ".jpg")
        staging_path = self.ephemeral.make_staging_path(out_ext)
        final_out_path = out_dir / f"{src_path.stem}_masked{out_ext}"

        # Enforce non-overwrite of original file
        if final_out_path.resolve() == src_path.resolve():
            final_out_path = out_dir / f"{src_path.stem}_redacted{out_ext}"

        if source_format == "PDF":
            artifact = redact_pdf_file(
                src_path,
                ir,
                redact_list,
                staging_path,
                requested_mode=pdf_mode,
                padding_px=padding_px,
            )
        else:
            assert loaded_img is not None
            seg_map = {s.segment_id: s for s in ir.segments}
            polygons: list[list[tuple[float, float]]] = []
            for c in redact_list:
                if c.segment_id and c.segment_id in seg_map and seg_map[c.segment_id].fallback_line_polygon:
                    polygons.append(seg_map[c.segment_id].fallback_line_polygon)  # type: ignore[arg-type]
                else:
                    for sp in c.resolved_spans:
                        poly = sp.polygon or (ir.geometry.get_polygon(sp.geom_id) if sp.geom_id is not None else None)
                        if poly:
                            polygons.append(poly)
            artifact = redact_image_file(
                loaded_img.bgr,
                polygons,
                staging_path,
                padding_px=padding_px,
                lossless=lossless_img,
            )

        peak_ram_bytes = max(peak_ram_bytes, proc.memory_info().rss)

        # --- Pass 4: VALIDATING (V1 ~ V7) ---
        states.append("VALIDATING")
        val_report = run_v1_to_v7_validation(
            source_format=source_format,
            staging_path=staging_path,
            final_output_path=final_out_path,
            candidates=candidates,
            artifact=artifact,
            ocr_detector=self.ocr,
            v6_mode=v6_mode,
            lossless_image=lossless_img,
            promote_atomic=True,
        )
        peak_ram_bytes = max(peak_ram_bytes, proc.memory_info().rss)

        if val_report.approved:
            final_status: Literal["COMPLETED", "REVIEW_REQUIRED", "QUARANTINED", "FAILED"] = "COMPLETED"
            out_sha = sha256_file(final_out_path)
            promoted_path: Optional[Path] = final_out_path
            rem_staging: Optional[Path] = None
        elif pending_reviews > 0 and all(
            val_report.results.get(k) == "PASS" for k in ("V1", "V2", "V3", "V4", "V5", "V6")
        ):
            final_status = "REVIEW_REQUIRED"
            out_sha = None
            promoted_path = None
            rem_staging = staging_path
        else:
            final_status = "QUARANTINED"
            out_sha = None
            promoted_path = None
            staging_path.unlink(missing_ok=True)
            rem_staging = None

        states.append(final_status)
        audit = AuditReport(
            job_id=jid,
            policy_profile=policy_profile,
            execution_mode=self.execution_mode,
            file_id=file_id,
            input_sha256=ir.input_sha256,
            output_sha256=out_sha,
            final_status=final_status,
            detected_counts_by_type=counts_by_type,
            review_counts={
                "pending": pending_reviews,
                "approved_redact": approved_redact_reviews,
                "approved_ignore": 0,
            },
            removed_hidden_items=ir.removed_hidden_items,
            validation_results=dict(val_report.results),
            failure_reasons=list(val_report.failure_reasons),
            duration_ms=int((time.perf_counter() - t0) * 1000),
            peak_ram_mb=int(peak_ram_bytes / (1024 * 1024)),
        )
        return PipelineResult(
            audit=audit,
            candidates=candidates,
            output_path=promoted_path,
            staging_path=rem_staging,
            state_history=states,
        )
