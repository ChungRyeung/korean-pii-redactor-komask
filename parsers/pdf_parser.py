"""PDF Parser: pikepdf Preflight + pypdfium2 Text/Charbox Extraction + CropBox/Rotate Mapping.

Implements v1.2 Rev.2 requirements:
- pikepdf structural preflight (OCG/AcroForm/XFA/JS/EmbeddedFiles/StructTreeRoot -> escalate)
- Page-by-page streaming text + charbox extraction into compact GeometryStore
- Unified MediaBox / CropBox / Rotate coordinate mapping to rendered pixel coordinates
- Off-CropBox clipped text detection (auto-escalate page to raster)
- Native scan DPI estimation so scanned pages are never wastefully upsampled
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pikepdf
import pypdfium2 as pdfium

from core.document_ir.models import DocumentIR
from core.security.manifest import sha256_file
from parsers.normalizer import normalize_text_with_intervals

DEFAULT_ESCALATE_KEYS = (
    "/OCProperties",
    "/AcroForm",
    "/XFA",
    "/JavaScript",
    "/JS",
    "/OpenAction",
    "/AA",
    "/EmbeddedFiles",
    "/RichMedia",
    "/StructTreeRoot",
    "/Names",
)


def pdf_pt_box_to_image_px(
    box_pt: tuple[float, float, float, float],
    cropbox_pt: tuple[float, float, float, float],
    rotation_deg: int,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float]:
    """Convert PDF user-space (left, bottom, right, top) to rendered image pixel (x1, y1, x2, y2)."""
    left, bottom, right, top = box_pt
    cx0, cy0, cx1, cy1 = cropbox_pt
    cw = max(1e-3, cx1 - cx0)
    ch = max(1e-3, cy1 - cy0)

    u0, u1 = left - cx0, right - cx0
    v0, v1 = bottom - cy0, top - cy0
    rot = int(rotation_deg) % 360

    if rot == 0:
        sx, sy = img_w / cw, img_h / ch
        x0, x1 = u0 * sx, u1 * sx
        y0, y1 = (ch - v1) * sy, (ch - v0) * sy
    elif rot == 90:
        sx, sy = img_w / ch, img_h / cw
        x0, x1 = v0 * sx, v1 * sx
        y0, y1 = u0 * sy, u1 * sy
    elif rot == 180:
        sx, sy = img_w / cw, img_h / ch
        x0, x1 = (cw - u1) * sx, (cw - u0) * sx
        y0, y1 = v0 * sy, v1 * sy
    elif rot == 270:
        sx, sy = img_w / ch, img_h / cw
        x0, x1 = (ch - v1) * sx, (ch - v0) * sx
        y0, y1 = (cw - u1) * sy, (cw - u0) * sy
    else:
        sx, sy = img_w / cw, img_h / ch
        x0, x1 = u0 * sx, u1 * sx
        y0, y1 = (ch - v1) * sy, (ch - v0) * sy

    px1 = max(0.0, min(float(img_w), min(x0, x1)))
    py1 = max(0.0, min(float(img_h), min(y0, y1)))
    px2 = max(0.0, min(float(img_w), max(x0, x1)))
    py2 = max(0.0, min(float(img_h), max(y0, y1)))
    return (px1, py1, px2, py2)


def preflight_pdf(pdf_path: Path, max_pages: int = 500) -> tuple[bool, list[str], list[str], dict[int, int]]:
    """Inspect PDF structure with pikepdf before choosing HYBRID vs HIGH_SECURITY."""
    escalate = False
    reasons: list[str] = []
    hidden_items: list[str] = []
    page_native_dpi: dict[int, int] = {}

    with pikepdf.open(pdf_path) as pdf:
        if len(pdf.pages) > max_pages:
            raise ValueError(f"PDF page count {len(pdf.pages)} exceeds limit {max_pages}")

        root = pdf.Root
        for key in DEFAULT_ESCALATE_KEYS:
            if key in root:
                if key == "/Names":
                    names_dict = root["/Names"]
                    if isinstance(names_dict, pikepdf.Dictionary):
                        for dangerous in ("/EmbeddedFiles", "/JavaScript"):
                            if dangerous in names_dict:
                                escalate = True
                                reasons.append(f"CATALOG_NAMES_{dangerous.lstrip('/')}")
                                hidden_items.append(f"PDF_{dangerous.lstrip('/')}")
                else:
                    escalate = True
                    reasons.append(f"CATALOG_{key.lstrip('/')}")
                    hidden_items.append(f"PDF_{key.lstrip('/')}")

        if "/Metadata" in root:
            hidden_items.append("PDF_XMP")
        if pdf.docinfo and len(pdf.docinfo) > 0:
            hidden_items.append("PDF_DOCINFO")
        if "/Outlines" in root:
            hidden_items.append("PDF_OUTLINES")

        for idx, page in enumerate(pdf.pages, start=1):
            if "/Annots" in page and len(page["/Annots"]) > 0:
                hidden_items.append("PDF_ANNOTS")
            # Estimate native image DPI if page contains large embedded raster XObjects
            resources = page.get("/Resources")
            if isinstance(resources, pikepdf.Dictionary) and "/XObject" in resources:
                xobjs = resources["/XObject"]
                mbox = page.get("/CropBox", page.get("/MediaBox"))
                if mbox is not None and len(mbox) == 4:
                    pw_in = max(0.5, abs(float(mbox[2]) - float(mbox[0])) / 72.0)
                    ph_in = max(0.5, abs(float(mbox[3]) - float(mbox[1])) / 72.0)
                    max_dpi = 0
                    for _xname, xobj in xobjs.items():
                        try:
                            if xobj.get("/Subtype") == pikepdf.Name.Image:
                                iw = int(xobj.get("/Width", 0))
                                ih = int(xobj.get("/Height", 0))
                                if iw > 200 and ih > 200:
                                    dpi_est = int(max(iw / pw_in, ih / ph_in))
                                    max_dpi = max(max_dpi, dpi_est)
                        except Exception:
                            pass
                    if max_dpi > 0:
                        page_native_dpi[idx] = max_dpi

    return escalate, sorted(set(reasons)), sorted(set(hidden_items)), page_native_dpi


def render_pdf_page_bgr(pdf_path: Path, page_index_0: int, dpi: int = 200) -> np.ndarray:
    """Render a single PDF page cleanly to BGR numpy array and release page immediately."""
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page = doc[page_index_0]
        try:
            scale = float(dpi) / 72.0
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil().convert("RGB")
            arr_rgb = np.asarray(pil_img, dtype=np.uint8)
            return cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
        finally:
            page.close()
    finally:
        doc.close()


def parse_pdf_to_ir(
    pdf_path: Path,
    file_id: str,
    *,
    max_pages: int = 500,
    ocr_detector=None,
    face_detector=None,
    barcode_detector=None,
    visual_pii_detector=None,
    ocr_dpi: int = 200,
) -> DocumentIR:
    """Parse PDF page-by-page (streaming) into DocumentIR with optional OCR/Vision on scanned pages."""
    from core.document_ir.models import PIICandidate, SourceSpan, TransformRecord

    escalate, reasons, hidden_items, page_native_dpi = preflight_pdf(pdf_path, max_pages=max_pages)

    ir = DocumentIR(
        file_id=file_id,
        source_format="PDF",
        input_sha256=sha256_file(pdf_path),
        escalate_to_high_security=escalate,
        escalation_reasons=reasons,
        removed_hidden_items=hidden_items,
        page_native_dpi=page_native_dpi,
    )

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        ir.page_count = len(doc)
        for p_idx in range(len(doc)):
            page_no = p_idx + 1
            page = doc[p_idx]
            try:
                pw, ph = page.get_size()
                rot = int(page.get_rotation() or 0) % 360
                crop = page.get_cropbox()
                if crop is None or len(crop) != 4:
                    crop = page.get_mediabox()
                crop_t = (float(crop[0]), float(crop[1]), float(crop[2]), float(crop[3]))
                ir.page_sizes_pt[page_no] = (float(pw), float(ph))
                ir.page_cropboxes_pt[page_no] = crop_t
                ir.page_rotations[page_no] = rot

                tpage = page.get_textpage()
                try:
                    n_chars = int(tpage.count_chars())
                    raw_text = tpage.get_text_range(0, n_chars) if n_chars > 0 else ""

                    char_geom_ids: list[Optional[int]] = []
                    off_crop = False
                    cx0, cy0, cx1, cy1 = crop_t
                    for ci in range(len(raw_text)):
                        try:
                            l, b, r, t = tpage.get_charbox(ci, loose=True)
                            if (r - l) > 0.1 and (t - b) > 0.1:
                                gid = ir.geometry.add_box(l, b, r, t)
                                char_geom_ids.append(gid)
                                # Check if visible text falls outside CropBox (hidden clipped PII)
                                if r < cx0 - 2.0 or l > cx1 + 2.0 or t < cy0 - 2.0 or b > cy1 + 2.0:
                                    off_crop = True
                            else:
                                char_geom_ids.append(None)
                        except Exception:
                            char_geom_ids.append(None)

                    if off_crop:
                        ir.page_has_off_crop_text.add(page_no)

                    if raw_text.strip():
                        seg = normalize_text_with_intervals(
                            raw_text,
                            segment_id=f"pdf_p{page_no}_text",
                            source_id=f"pdf_page_{page_no}",
                            source_type="PDF_TEXT",
                            page=page_no,
                            node_id=f"page/{page_no}/text",
                            coordinate_space="PDF_PT",
                            char_geom_ids=char_geom_ids,
                            join_broken_digit_lines=True,
                        )
                        ir.segments.append(seg)
                finally:
                    tpage.close()

                # Determine if page is scanned / contains images requiring OCR or visual checks
                text_chars = len(raw_text.strip()) if "raw_text" in locals() else 0
                has_embedded_img = page_no in page_native_dpi
                is_scanned = text_chars < 20 and has_embedded_img
                ir.page_is_scanned[page_no] = is_scanned

                need_render = (is_scanned and ocr_detector is not None) or (
                    has_embedded_img and (
                        face_detector is not None
                        or barcode_detector is not None
                        or visual_pii_detector is not None
                    )
                )
                if need_render:
                    eff_dpi = min(ocr_dpi, page_native_dpi.get(page_no, ocr_dpi)) if is_scanned else ocr_dpi
                    eff_dpi = max(150, eff_dpi)
                    scale = float(eff_dpi) / 72.0
                    bitmap = page.render(scale=scale)
                    pil_img = bitmap.to_pil().convert("RGB")
                    img_bgr = cv2.cvtColor(np.asarray(pil_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                    ih, iw = img_bgr.shape[:2]

                    tf_id = f"pdf_p{page_no}_render_{eff_dpi}dpi"
                    ir.transforms[tf_id] = TransformRecord(
                        transform_id=tf_id,
                        kind="PDF_TO_PX",
                        angle_deg=rot,
                        src_width=iw,
                        src_height=ih,
                        scale_x=float(eff_dpi) / 72.0,
                        scale_y=float(eff_dpi) / 72.0,
                    )

                    if is_scanned and ocr_detector is not None:
                        ocr_lines, _rot_deg = ocr_detector.detect(img_bgr, allow_rotation_retry=True)
                        for li, line in enumerate(ocr_lines):
                            if not line.text.strip():
                                continue
                            seg = normalize_text_with_intervals(
                                line.text,
                                segment_id=f"pdf_p{page_no}_ocr_{li}",
                                source_id=f"pdf_page_{page_no}_ocr",
                                source_type="OCR",
                                page=page_no,
                                node_id=f"page/{page_no}/ocr/{li}",
                                coordinate_space="IMAGE_PX",
                                transform_id=tf_id,
                                fallback_line_polygon=line.polygon,
                                join_broken_digit_lines=False,
                            )
                            ir.segments.append(seg)

                    if face_detector is not None and has_embedded_img:
                        for fi, fb in enumerate(face_detector.detect(img_bgr)):
                            poly = [(fb.x1, fb.y1), (fb.x2, fb.y1), (fb.x2, fb.y2), (fb.x1, fb.y2)]
                            gid = ir.geometry.add_polygon(poly)
                            ir.visual_candidates.append(
                                PIICandidate(
                                    entity_type="FACE",
                                    risk_tier="VISUAL",
                                    page=page_no,
                                    resolved_spans=[
                                        SourceSpan(
                                            source_id=f"pdf_p{page_no}_face_{fi}",
                                            raw_start=0,
                                            raw_end=0,
                                            geom_id=gid,
                                            polygon=poly,
                                            coordinate_space="IMAGE_PX",
                                            transform_id=tf_id,
                                        )
                                    ],
                                    confidence=min(1.0, max(0.0, fb.score)),
                                    detectors=["VISION_YUNET"],
                                    hard_positive=True,
                                    decision="REDACT",
                                )
                            )

                    if barcode_detector is not None and has_embedded_img:
                        for bi, bh in enumerate(barcode_detector.detect(img_bgr)):
                            gid = ir.geometry.add_polygon(bh.polygon)
                            if bh.decoded_ok and bh.text.strip():
                                qr_seg = normalize_text_with_intervals(
                                    bh.text,
                                    segment_id=f"pdf_p{page_no}_qr_{bi}",
                                    source_id=f"pdf_p{page_no}_qr_{bi}",
                                    source_type="QR_TEXT",
                                    page=page_no,
                                    coordinate_space="IMAGE_PX",
                                    transform_id=tf_id,
                                    fallback_line_polygon=bh.polygon,
                                    join_broken_digit_lines=False,
                                )
                                ir.segments.append(qr_seg)
                            ir.visual_candidates.append(
                                PIICandidate(
                                    entity_type="QR_BARCODE",
                                    risk_tier="VISUAL",
                                    segment_id=f"pdf_p{page_no}_qr_{bi}" if bh.decoded_ok else None,
                                    page=page_no,
                                    matched_text=bh.text if bh.decoded_ok else None,
                                    resolved_spans=[
                                        SourceSpan(
                                            source_id=f"pdf_p{page_no}_qr_{bi}",
                                            raw_start=0,
                                            raw_end=len(bh.text),
                                            geom_id=gid,
                                            polygon=bh.polygon,
                                            coordinate_space="IMAGE_PX",
                                            transform_id=tf_id,
                                        )
                                    ],
                                    confidence=0.95 if bh.decoded_ok else 0.70,
                                    detectors=["VISION_ZXING"],
                                    hard_positive=not bh.decoded_ok,
                                    decision="REVIEW" if not bh.decoded_ok else "IGNORE",
                                )
                            )

                    if visual_pii_detector is not None and has_embedded_img:
                        for vi, vb in enumerate(visual_pii_detector.detect(img_bgr)):
                            poly = [(vb.x1, vb.y1), (vb.x2, vb.y1), (vb.x2, vb.y2), (vb.x1, vb.y2)]
                            gid = ir.geometry.add_polygon(poly)
                            ir.visual_candidates.append(
                                PIICandidate(
                                    entity_type=vb.entity_type,
                                    risk_tier="VISUAL",
                                    page=page_no,
                                    resolved_spans=[
                                        SourceSpan(
                                            source_id=f"pdf_p{page_no}_dfine_{vi}",
                                            raw_start=0,
                                            raw_end=0,
                                            geom_id=gid,
                                            polygon=poly,
                                            coordinate_space="IMAGE_PX",
                                            transform_id=tf_id,
                                        )
                                    ],
                                    confidence=min(1.0, max(0.0, vb.score)),
                                    detectors=["VISION_DFINE"],
                                    hard_positive=True,
                                    decision="REDACT",
                                )
                            )
            finally:
                page.close()
    finally:
        doc.close()

    return ir
