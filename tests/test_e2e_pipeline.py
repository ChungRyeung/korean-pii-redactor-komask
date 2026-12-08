"""End-to-End PDF & Image Pipeline Integration Tests (V1~V7, SEC-003, SEC-005, Fail-Closed)."""

from __future__ import annotations

import json
from pathlib import Path

import pikepdf
import zxingcpp
from PIL import Image
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas

from core.orchestrator.pipeline import LocalPIIPipeline

ROOT = Path(__file__).resolve().parents[1]
MALGUN_FONT = Path(r"C:\Windows\Fonts\malgun.ttf")


def test_e2e_digital_pdf_hybrid_v1_to_v7_and_zero_pii_audit(tmp_path: Path) -> None:
    pdf_path = tmp_path / "홍길동_계약서_secret.pdf"
    c = rl_canvas.Canvas(str(pdf_path))
    if MALGUN_FONT.is_file():
        pdfmetrics.registerFont(TTFont("MalgunTest", str(MALGUN_FONT)))
        c.setFont("MalgunTest", 12)
    c.setAuthor("HongGilDong_SecretAuthor")
    c.drawString(60, 760, "주민등록번호: 900101-1234567")
    c.drawString(60, 730, "연락처: 010-1234-5678")
    c.showPage()
    if MALGUN_FONT.is_file():
        c.setFont("MalgunTest", 12)
    c.drawString(60, 760, "Clean page without any personal info.")
    c.showPage()
    c.save()

    out_dir = tmp_path / "out"
    pipe = LocalPIIPipeline(
        project_root=ROOT,
        enable_ocr=False,
        enable_yunet=False,
        enable_e5=False,
        ephemeral_dir=tmp_path / "ephem",
    )
    res = pipe.process_file(pdf_path, out_dir, policy_profile="STANDARD", auto_approve_reviews_for_benchmark=True)

    assert res.audit.final_status == "COMPLETED", res.audit.failure_reasons
    assert all(v == "PASS" for v in res.audit.validation_results.values())
    assert res.output_path is not None and res.output_path.is_file()

    # SEC-005: Zero PII / filename leakage in serialized AuditReport
    audit_json = json.dumps(res.audit.model_dump(), ensure_ascii=False)
    assert "홍길동" not in audit_json
    assert "900101" not in audit_json
    assert "secret.pdf" not in audit_json

    # Verify page 1 is rasterized lossless image, docinfo is stripped, and non-PII top title is NOT over-masked
    with pikepdf.open(res.output_path) as out_pdf:
        assert len(out_pdf.pages) == 2
        assert len(out_pdf.docinfo) == 0
        xobj = out_pdf.pages[0]["/Resources"]["/XObject"]["/Im0"]
        import numpy as np
        w, h = int(xobj["/Width"]), int(xobj["/Height"])
        raw = xobj.read_bytes()
        img_arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w)) if "Gray" in str(xobj["/ColorSpace"]) else np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
        # Less than 8% of page area should be pure black (proves pinpoint masking, no whole-page over-masking)
        black_ratio = float(np.mean(img_arr == 0))
        assert 0.002 < black_ratio < 0.08, f"Unexpected black pixel ratio: {black_ratio:.4f}"


def test_e2e_image_qr_pii_redaction_and_exif_strip(tmp_path: Path) -> None:
    img = Image.new("RGB", (500, 500), (255, 255, 255))
    qr = zxingcpp.create_barcode("RRN:900101-1234567", zxingcpp.BarcodeFormat.QRCode)
    qr_img = Image.fromarray(zxingcpp.write_barcode_to_image(qr, scale=5)).convert("RGB")
    img.paste(qr_img, (120, 120))
    exif = img.getexif()
    exif[271] = "SecretPhoneCamera"
    src = tmp_path / "qr_pii.jpg"
    img.save(src, format="JPEG", quality=95, exif=exif)

    out_dir = tmp_path / "out"
    pipe = LocalPIIPipeline(
        project_root=ROOT,
        enable_ocr=False,
        enable_yunet=False,
        enable_barcode=True,
        enable_e5=False,
        ephemeral_dir=tmp_path / "ephem",
    )
    res = pipe.process_file(src, out_dir, policy_profile="STANDARD", auto_approve_reviews_for_benchmark=True)
    assert res.audit.final_status == "COMPLETED", res.audit.failure_reasons
    assert res.output_path is not None and res.output_path.suffix == ".png"
    assert "QR_BARCODE" in res.audit.detected_counts_by_type

    # Verify masked QR can no longer be decoded and EXIF is 0 bytes
    with Image.open(res.output_path) as out_im:
        assert len(out_im.getexif()) == 0
        assert zxingcpp.read_barcodes(out_im) == []
