"""Unit & integration tests for Pure-CPU D-FINE-N 4-Class Visual PII Detector (Stage 4)."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from core.orchestrator.pipeline import LocalPIIPipeline
from detectors.vision.dfine_detector import DFineVisualDetector

ROOT = Path(__file__).resolve().parents[1]
DFINE_MODEL = ROOT / "models" / "vision" / "dfine_n_pii.onnx"
DFINE_LBL = ROOT / "models" / "vision" / "dfine_label_map.json"
OOD_DIR = ROOT / "datasets" / "vision_eval_ood" / "images"


@pytest.mark.skipif(not DFINE_MODEL.is_file(), reason="D-FINE-N ONNX model not staged yet")
def test_dfine_cpu_only_and_four_classes() -> None:
    det = DFineVisualDetector(
        model_path=DFINE_MODEL,
        label_map_path=DFINE_LBL if DFINE_LBL.is_file() else None,
        num_threads=4,
    )
    assert det.session.get_providers() == ["CPUExecutionProvider"]

    checks = [
        ("doc_stamp_0000.jpg", "STAMP"),
        ("doc_sig_0000.jpg", "SIGNATURE"),
        ("id_scene_0000.jpg", "ID_CARD"),
        ("plate_scene_0000.jpg", "LICENSE_PLATE"),
    ]
    for fname, expected in checks:
        p = OOD_DIR / fname
        if not p.is_file():
            continue
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        hits = det.detect(bgr)
        assert any(h.entity_type == expected for h in hits), f"Missed {expected} on {fname}: {hits}"


@pytest.mark.skipif(not DFINE_MODEL.is_file(), reason="D-FINE-N ONNX model not staged yet")
def test_dfine_e2e_redaction_and_hard_negative_clean(tmp_path: Path) -> None:
    pipe = LocalPIIPipeline(
        ROOT,
        enable_ocr=True,
        enable_yunet=True,
        enable_barcode=True,
        enable_dfine=True,
        enable_e5=True,
        enable_ner=True,
        enable_track_b=False,
    )
    assert pipe.dfine is not None

    id_img = OOD_DIR / "id_scene_0000.jpg"
    if id_img.is_file():
        res = pipe.process_file(id_img, tmp_path / "out_id", policy_profile="STANDARD")
        assert res.audit.final_status in ("COMPLETED", "REVIEW_REQUIRED")
        assert any(c.entity_type == "ID_CARD" and c.decision == "REDACT" for c in res.candidates)
        assert res.audit.validation_results.get("V1") == "PASS"

    hn_img = OOD_DIR / "hn_doc_0000.jpg"
    if hn_img.is_file():
        res_hn = pipe.process_file(hn_img, tmp_path / "out_hn", policy_profile="STANDARD")
        dfine_fp = [c for c in res_hn.candidates if "VISION_DFINE" in c.detectors and c.decision == "REDACT"]
        assert not dfine_fp, f"Unexpected D-FINE-N FP on clean hard negative doc: {dfine_fp}"

    # Deterministic QR arbitration: clean QR code must never be misclassified as STAMP
    qr_clean = ROOT / "datasets" / "eval_v1" / "images" / "img_46_qr_clean.png"
    if qr_clean.is_file():
        res_qr = pipe.process_file(qr_clean, tmp_path / "out_qr", policy_profile="STANDARD")
        assert not any(c.decision in ("REDACT", "REVIEW") for c in res_qr.candidates), (
            f"Clean QR falsely flagged: {res_qr.candidates}"
        )
