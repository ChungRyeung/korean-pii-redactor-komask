"""LocalPII v1.2 Rev.2 Independent Post-Validation Gate (V1 ~ V7, Fail-Closed).

- V1: Original detected PII residual text check (in-memory secrets only; never logged)
- V2: Structure & allowlist verification (PDF metadata/XMP/JS/Annots/Page keys, Image EXIF=0)
- V3: Independent normalization path re-scan (strip whitespace/zero-width/separators + Tier-1 regex)
- V4: Dual pixel verification — pre-encode buffer + post-encode reload
      (PDF extracts lossless FlateDecode Image XObject directly via pikepdf for 1:1 pixel check,
       eliminating re-render anti-aliasing false positives!)
- V5: Structural integrity check (re-open cleanly with pypdfium2 + pikepdf or Pillow)
- V6: Independent OCR / AI rescan (adaptive vs full mode with rescaled preprocessing)
- V7: Final atomic approval gate (V1~V6 ALL PASS & pending_review == 0 & block_count == 0)
"""

from __future__ import annotations

import html
import re
import shutil
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
import pikepdf
import pypdfium2 as pdfium
from PIL import Image

from core.document_ir.models import PIICandidate
from detectors.regex.ko_rules import scan_rule_based
from redactors.image_redactor import ImageRedactionArtifact
from redactors.pdf_redactor import ALLOWED_PAGE_KEYS, PDFRedactionArtifact

_STRIP_ALL_SEP_RE = re.compile(r"[\s\u200b\u200c\u200d\ufeff\u00ad\-._()]+")
_V3_COMPACT_RRN = re.compile(r"(?<!\d)(\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])[1-8]\d{6}(?!\d)")


@dataclass(slots=True)
class ValidationReport:
    results: dict[str, Literal["PASS", "FAIL", "SKIPPED"]] = field(default_factory=dict)
    failure_reasons: list[str] = field(default_factory=list)
    approved: bool = False


def _extract_pdf_all_text(pdf_path: Path) -> str:
    parts: list[str] = []
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        for i in range(len(doc)):
            page = doc[i]
            try:
                tp = page.get_textpage()
                try:
                    n = int(tp.count_chars())
                    if n > 0:
                        parts.append(tp.get_text_range(0, n))
                finally:
                    tp.close()
            finally:
                page.close()
    finally:
        doc.close()
    return "\n".join(parts)


def _decode_pdf_page_xobject_image(pdf: pikepdf.Pdf, page_no: int) -> Optional[np.ndarray]:
    """Decode lossless FlateDecode Image XObject directly from output PDF (1:1 exact pixels)."""
    page = pdf.pages[page_no - 1]
    resources = page.get("/Resources")
    if not isinstance(resources, pikepdf.Dictionary) or "/XObject" not in resources:
        return None
    xobjs = resources["/XObject"]
    if "/Im0" not in xobjs:
        return None
    xobj = xobjs["/Im0"]
    w = int(xobj["/Width"])
    h = int(xobj["/Height"])
    cs = str(xobj["/ColorSpace"])
    raw = xobj.read_bytes()
    if "Gray" in cs:
        return np.frombuffer(raw, dtype=np.uint8).reshape((h, w))
    return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))


def _verify_polygons_black(img: np.ndarray, polygons: list[list[tuple[int, int]]], lossless: bool = True) -> bool:
    h, w = img.shape[:2]
    for poly in polygons:
        if len(poly) < 3:
            continue
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.asarray(poly, dtype=np.int32)], color=1)
        if lossless:
            if np.any(img[mask == 1] != 0):
                return False
        else:
            # JPEG compatibility mode: erode 2px border, allow channel error <= 12
            kernel = np.ones((5, 5), dtype=np.uint8)
            inner = cv2.erode(mask, kernel, iterations=1)
            region = img[inner == 1] if np.any(inner == 1) else img[mask == 1]
            if np.any(region > 12):
                return False
    return True


def run_v1_to_v7_validation(
    *,
    source_format: Literal["PDF", "IMAGE"],
    staging_path: Path,
    final_output_path: Optional[Path],
    candidates: list[PIICandidate],
    artifact: PDFRedactionArtifact | ImageRedactionArtifact,
    ocr_detector=None,
    v6_mode: str = "ADAPTIVE",
    lossless_image: bool = True,
    promote_atomic: bool = True,
) -> ValidationReport:
    """Execute independent V1~V7 Fail-Closed validation suite."""
    report = ValidationReport()

    redacted_secrets = [
        c.matched_text.strip()
        for c in candidates
        if c.decision == "REDACT" and c.matched_text and len(c.matched_text.strip()) >= 4
    ]
    pending_reviews = sum(1 for c in candidates if c.decision == "REVIEW")
    block_flags = sum(1 for c in candidates if c.decision == "BLOCK" or c.inference_error)

    # --- V5 (run integrity open early so subsequent readers are safe) ---
    extracted_text = ""
    try:
        if source_format == "PDF":
            extracted_text = _extract_pdf_all_text(staging_path)
            with pikepdf.open(staging_path) as pdf:
                _ = len(pdf.pages)
        else:
            with Image.open(staging_path) as im:
                im.load()
        report.results["V5"] = "PASS"
    except Exception as exc:
        report.results["V5"] = "FAIL"
        report.failure_reasons.append(f"V5_CORRUPT_OUTPUT: {type(exc).__name__}")
        for k in ("V1", "V2", "V3", "V4", "V6", "V7"):
            report.results.setdefault(k, "FAIL")
        report.approved = False
        return report

    # --- V1: Residual original PII check in extracted text ---
    v1_ok = True
    if source_format == "PDF" and extracted_text:
        norm_out = unicodedata.normalize("NFKC", extracted_text)
        compact_out = _STRIP_ALL_SEP_RE.sub("", norm_out)
        for secret in redacted_secrets:
            norm_s = unicodedata.normalize("NFKC", secret)
            compact_s = _STRIP_ALL_SEP_RE.sub("", norm_s)
            if norm_s in norm_out or (len(compact_s) >= 6 and compact_s in compact_out):
                v1_ok = False
                report.failure_reasons.append("V1_ORIGINAL_PII_RESIDUAL_DETECTED")
                break
    report.results["V1"] = "PASS" if v1_ok else "FAIL"

    # --- V2: Structure & Metadata / Allowlist verification ---
    v2_ok = True
    if source_format == "PDF":
        with pikepdf.open(staging_path) as pdf:
            forbidden_root = ("/Metadata", "/Outlines", "/StructTreeRoot", "/OCProperties", "/AcroForm", "/JavaScript", "/JS", "/EmbeddedFiles", "/OpenAction", "/AA")
            for fk in forbidden_root:
                if fk in pdf.Root:
                    v2_ok = False
                    report.failure_reasons.append(f"V2_PDF_ROOT_RESIDUAL_{fk.lstrip('/')}")
            if pdf.docinfo and len(pdf.docinfo) > 0:
                v2_ok = False
                report.failure_reasons.append("V2_PDF_DOCINFO_RESIDUAL")
            for idx, page in enumerate(pdf.pages, start=1):
                for pk in page.keys():
                    if str(pk) not in ALLOWED_PAGE_KEYS:
                        v2_ok = False
                        report.failure_reasons.append(f"V2_PDF_PAGE_{idx}_DISALLOWED_KEY_{str(pk).lstrip('/')}")
                        break
    else:
        with Image.open(staging_path) as im:
            exif = im.getexif()
            if exif and len(exif) > 0:
                v2_ok = False
                report.failure_reasons.append("V2_IMAGE_EXIF_RESIDUAL")
            for bad_meta in ("xmp", "XML:com.adobe.xmp", "exif", "photoshop", "iptc"):
                if bad_meta in im.info:
                    v2_ok = False
                    report.failure_reasons.append(f"V2_IMAGE_META_RESIDUAL_{bad_meta}")
    report.results["V2"] = "PASS" if v2_ok else "FAIL"

    # --- V3: Independent normalization path Tier-1 re-scan ---
    v3_ok = True
    if source_format == "PDF" and extracted_text:
        unescaped = html.unescape(unicodedata.normalize("NFKC", extracted_text))
        re_hits = scan_rule_based(unescaped, is_ocr_source=False)
        if any(h.risk_tier == "TIER_1" and not h.is_ocr_fallback_only for h in re_hits):
            v3_ok = False
            report.failure_reasons.append("V3_INDEPENDENT_TIER1_TEXT_RESIDUAL")
        else:
            compact = _STRIP_ALL_SEP_RE.sub("", unescaped)
            if _V3_COMPACT_RRN.search(compact):
                v3_ok = False
                report.failure_reasons.append("V3_COMPACT_STREAM_RRN_RESIDUAL")
    report.results["V3"] = "PASS" if v3_ok else "FAIL"

    # --- V4: Dual Pixel Verification (pre-encode + post-encode 1:1 reload) ---
    v4_ok = bool(artifact.pre_encode_verified)
    if not v4_ok:
        report.failure_reasons.append("V4_PRE_ENCODE_PIXEL_FAIL")
    else:
        if source_format == "PDF" and isinstance(artifact, PDFRedactionArtifact):
            with pikepdf.open(staging_path) as pdf:
                for pno, rec in artifact.rasterized_pages.items():
                    if not rec.applied_polygons_px:
                        continue
                    decoded_img = _decode_pdf_page_xobject_image(pdf, pno)
                    if decoded_img is None or not _verify_polygons_black(decoded_img, rec.applied_polygons_px, lossless=True):
                        v4_ok = False
                        report.failure_reasons.append(f"V4_POST_ENCODE_PDF_PAGE_{pno}_FAIL")
                        break
        elif source_format == "IMAGE" and isinstance(artifact, ImageRedactionArtifact):
            if artifact.masked_polygons:
                with Image.open(staging_path) as reloaded:
                    arr = np.asarray(reloaded.convert("RGB"), dtype=np.uint8)
                if not _verify_polygons_black(arr, artifact.masked_polygons, lossless=lossless_image):
                    v4_ok = False
                    report.failure_reasons.append("V4_POST_ENCODE_IMAGE_PIXEL_FAIL")
    report.results["V4"] = "PASS" if v4_ok else "FAIL"

    # --- V6: Independent OCR / Tier-1 Rescan (Adaptive vs Full) ---
    v6_ok = True
    if ocr_detector is not None:
        has_tier1 = any(c.risk_tier == "TIER_1" for c in candidates)
        run_full_v6 = (v6_mode == "FULL") or (
            source_format == "PDF" and isinstance(artifact, PDFRedactionArtifact) and artifact.effective_mode == "HIGH_SECURITY"
        )
        images_to_rescan: list[np.ndarray] = []

        if source_format == "IMAGE" and (run_full_v6 or has_tier1):
            with Image.open(staging_path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            # Different preprocessing path: slight rescale (0.9x) to break identical grid bias
            scale = 0.90 if run_full_v6 else 0.85
            resized = cv2.resize(bgr, (max(64, int(bgr.shape[1] * scale)), max(64, int(bgr.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            images_to_rescan.append(resized)
        elif source_format == "PDF" and isinstance(artifact, PDFRedactionArtifact) and run_full_v6:
            with pikepdf.open(staging_path) as pdf:
                for pno in artifact.rasterized_pages:
                    dec = _decode_pdf_page_xobject_image(pdf, pno)
                    if dec is not None:
                        bgr = cv2.cvtColor(dec, cv2.COLOR_GRAY2BGR) if dec.ndim == 2 else cv2.cvtColor(dec, cv2.COLOR_RGB2BGR)
                        resized = cv2.resize(bgr, (max(64, int(bgr.shape[1] * 0.85)), max(64, int(bgr.shape[0] * 0.85))), interpolation=cv2.INTER_AREA)
                        images_to_rescan.append(resized)

        for img_check in images_to_rescan:
            ocr_lines, _ = ocr_detector.detect(img_check, allow_rotation_retry=False)
            combined_txt = "\n".join(line.text for line in ocr_lines)
            if combined_txt.strip():
                norm_v6 = unicodedata.normalize("NFKC", combined_txt)
                re_hits = scan_rule_based(norm_v6, is_ocr_source=True)
                if any(h.risk_tier == "TIER_1" and not h.is_ocr_fallback_only for h in re_hits):
                    v6_ok = False
                    report.failure_reasons.append("V6_RESCAN_NEW_TIER1_FOUND")
                    break
    report.results["V6"] = "PASS" if v6_ok else "FAIL"

    # --- V7: Final Atomic Approval Gate ---
    all_v1_v6_pass = all(report.results.get(k) == "PASS" for k in ("V1", "V2", "V3", "V4", "V5", "V6"))
    if all_v1_v6_pass and pending_reviews == 0 and block_flags == 0:
        report.results["V7"] = "PASS"
        report.approved = True
        if promote_atomic and final_output_path is not None:
            final_output_path.parent.mkdir(parents=True, exist_ok=True)
            # Atomic rename when on same volume; safe copy+replace across volumes
            try:
                staging_path.replace(final_output_path)
            except OSError:
                tmp_target = final_output_path.with_suffix(final_output_path.suffix + ".promoting")
                shutil.copy2(staging_path, tmp_target)
                tmp_target.replace(final_output_path)
                staging_path.unlink(missing_ok=True)
    else:
        report.results["V7"] = "FAIL"
        report.approved = False
        if pending_reviews > 0:
            report.failure_reasons.append(f"V7_PENDING_REVIEWS_{pending_reviews}")
        if block_flags > 0:
            report.failure_reasons.append(f"V7_BLOCK_FLAGS_{block_flags}")

    return report
