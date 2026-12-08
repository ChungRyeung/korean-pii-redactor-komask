"""AGPL-Free Irreversible PDF Redactor (pypdfium2 + pikepdf + Pillow).

Implements v1.2 Rev.2 requirements:
- Never modifies source PDF in-place; constructs brand new pikepdf.Pdf.new().
- Clean (non-PII) pages in HYBRID mode are copied and stripped to strict page-key
  allowlist (/Type, /MediaBox, /CropBox, /Rotate, /Resources, /Contents, /UserUnit).
- PII-detected pages (or all pages in HIGH_SECURITY / escalated mode) are streamed
  page-by-page with adaptive DPI (text 250 DPI + 8-bit grayscale for monochrome;
  scanned/photo capped at native DPI / 200 DPI), masked to exact (0,0,0), and
  embedded as 100% lossless FlateDecode Image XObjects.
- Strips docinfo, XMP metadata, Outlines, StructTreeRoot, AcroForm, JS, EmbeddedFiles,
  and unreferenced resources.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pikepdf
import pypdfium2 as pdfium
from PIL import Image

from core.document_ir.models import DocumentIR, PIICandidate
from parsers.pdf_parser import pdf_pt_box_to_image_px
from redactors.image_redactor import fill_polygons_black

ALLOWED_PAGE_KEYS = {
    "/Type",
    "/Parent",
    "/MediaBox",
    "/CropBox",
    "/Rotate",
    "/Resources",
    "/Contents",
    "/UserUnit",
}


@dataclass(slots=True)
class RasterizedPageRecord:
    page_no: int
    width_px: int
    height_px: int
    color_mode: str                         # "RGB" or "L"
    applied_polygons_px: list[list[tuple[int, int]]]
    pre_encode_verified: bool
    dpi_used: int


@dataclass(slots=True)
class PDFRedactionArtifact:
    staging_path: Path
    effective_mode: str                     # "HYBRID" or "HIGH_SECURITY"
    rasterized_pages: dict[int, RasterizedPageRecord] = field(default_factory=dict)
    copied_clean_pages: list[int] = field(default_factory=list)
    pre_encode_verified: bool = True


def _is_nearly_grayscale(img_rgb: np.ndarray) -> bool:
    """Fast subsample check for monochrome/grayscale text pages to save 3x lossless PDF size."""
    sub = img_rgb[::4, ::4]
    diff_rg = np.abs(sub[:, :, 0].astype(np.int16) - sub[:, :, 1].astype(np.int16))
    diff_gb = np.abs(sub[:, :, 1].astype(np.int16) - sub[:, :, 2].astype(np.int16))
    return bool(np.max(diff_rg) <= 6 and np.max(diff_gb) <= 6)


def _append_lossless_image_page(
    out_pdf: pikepdf.Pdf,
    img_arr: np.ndarray,
    width_pt: float,
    height_pt: float,
) -> None:
    """Embed an exact lossless FlateDecode Image XObject as a clean brand-new PDF page."""
    if img_arr.ndim == 2:
        h, w = img_arr.shape
        color_space = pikepdf.Name.DeviceGray
        raw_bytes = np.ascontiguousarray(img_arr, dtype=np.uint8).tobytes()
    else:
        h, w, _ = img_arr.shape
        color_space = pikepdf.Name.DeviceRGB
        raw_bytes = np.ascontiguousarray(img_arr, dtype=np.uint8).tobytes()

    compressed = zlib.compress(raw_bytes, level=6)
    img_stream = pikepdf.Stream(out_pdf, compressed)
    img_stream["/Type"] = pikepdf.Name.XObject
    img_stream["/Subtype"] = pikepdf.Name.Image
    img_stream["/Width"] = w
    img_stream["/Height"] = h
    img_stream["/ColorSpace"] = color_space
    img_stream["/BitsPerComponent"] = 8
    img_stream["/Filter"] = pikepdf.Name.FlateDecode

    content_cmd = f"q {width_pt:.4f} 0 0 {height_pt:.4f} 0 0 cm /Im0 Do Q".encode("ascii")
    content_stream = pikepdf.Stream(out_pdf, content_cmd)

    page_dict = pikepdf.Dictionary(
        Type=pikepdf.Name.Page,
        MediaBox=pikepdf.Array([0, 0, float(width_pt), float(height_pt)]),
        Resources=pikepdf.Dictionary(
            XObject=pikepdf.Dictionary(Im0=img_stream),
        ),
        Contents=content_stream,
    )
    out_pdf.pages.append(pikepdf.Page(page_dict))


def _collect_page_polygons_in_render_px(
    page_no: int,
    ir: DocumentIR,
    redact_candidates: list[PIICandidate],
    img_w: int,
    img_h: int,
) -> list[list[tuple[float, float]]]:
    """Map all confirmed REDACT candidates on page_no into rendered (img_w, img_h) pixel polygons."""
    cropbox = ir.page_cropboxes_pt.get(page_no, (0.0, 0.0, 595.0, 842.0))
    rotation = ir.page_rotations.get(page_no, 0)
    seg_by_id = {s.segment_id: s for s in ir.segments}

    polygons: list[list[tuple[float, float]]] = []

    for cand in redact_candidates:
        if cand.page != page_no:
            continue

        added_any = False

        # Case 1: Text segment with PDF charbox geometry
        if cand.segment_id and cand.segment_id in seg_by_id:
            seg = seg_by_id[cand.segment_id]
            if seg.source_type == "PDF_TEXT" and seg.char_geom_ids and cand.norm_start is not None and cand.norm_end is not None:
                spans = seg.resolve_range(cand.norm_start, cand.norm_end)
                raw_indices: set[int] = set()
                for sp in spans:
                    for ri in range(max(0, sp.raw_start), min(len(seg.char_geom_ids), sp.raw_end)):
                        raw_indices.add(ri)
                # Group contiguous characters by visual line (y-overlap) so wrapped PII masks every line cleanly
                char_boxes_px: list[tuple[float, float, float, float]] = []
                for ri in sorted(raw_indices):
                    gid = seg.char_geom_ids[ri]
                    if gid is not None:
                        box_pt = ir.geometry.get_box(gid)
                        char_boxes_px.append(pdf_pt_box_to_image_px(box_pt, cropbox, rotation, img_w, img_h))

                if char_boxes_px:
                    # Cluster into horizontal line bands
                    line_groups: list[list[tuple[float, float, float, float]]] = []
                    for bx in char_boxes_px:
                        placed = False
                        b_mid_y = 0.5 * (bx[1] + bx[3])
                        for grp in line_groups:
                            g_y1 = min(g[1] for g in grp)
                            g_y2 = max(g[3] for g in grp)
                            if g_y1 - 4.0 <= b_mid_y <= g_y2 + 4.0:
                                grp.append(bx)
                                placed = True
                                break
                        if not placed:
                            line_groups.append([bx])

                    for grp in line_groups:
                        x1 = min(g[0] for g in grp)
                        y1 = min(g[1] for g in grp)
                        x2 = max(g[2] for g in grp)
                        y2 = max(g[3] for g in grp)
                        polygons.append([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
                        added_any = True

            # Case 2: OCR / QR segment fallback line polygon (scaled if render DPI differs)
            if not added_any and seg.fallback_line_polygon:
                tf = ir.transforms.get(seg.norm_to_source_spans[0].sources[0].transform_id or "") if seg.norm_to_source_spans else None
                sx = (img_w / float(tf.src_width)) if (tf and tf.src_width > 0) else 1.0
                sy = (img_h / float(tf.src_height)) if (tf and tf.src_height > 0) else 1.0
                polygons.append([(x * sx, y * sy) for x, y in seg.fallback_line_polygon])
                added_any = True

        # Case 3: Visual candidates (FACE, QR_BARCODE, etc.) with resolved_spans polygon
        if not added_any:
            for sp in cand.resolved_spans:
                poly = sp.polygon
                if poly is None and sp.geom_id is not None:
                    poly = ir.geometry.get_polygon(sp.geom_id)
                if not poly:
                    continue
                if sp.coordinate_space == "PDF_PT":
                    xs = [p[0] for p in poly]
                    ys = [p[1] for p in poly]
                    px1, py1, px2, py2 = pdf_pt_box_to_image_px(
                        (min(xs), min(ys), max(xs), max(ys)), cropbox, rotation, img_w, img_h
                    )
                    polygons.append([(px1, py1), (px2, py1), (px2, py2), (px1, py2)])
                else:
                    tf = ir.transforms.get(sp.transform_id or "")
                    sx = (img_w / float(tf.src_width)) if (tf and tf.src_width > 0) else 1.0
                    sy = (img_h / float(tf.src_height)) if (tf and tf.src_height > 0) else 1.0
                    polygons.append([(x * sx, y * sy) for x, y in poly])
                added_any = True

    return polygons


def redact_pdf_file(
    src_pdf_path: Path,
    ir: DocumentIR,
    redact_candidates: list[PIICandidate],
    staging_path: Path,
    *,
    requested_mode: str = "HYBRID",
    text_dpi: int = 250,
    scan_max_dpi: int = 200,
    padding_px: int = 6,
) -> PDFRedactionArtifact:
    """Create a brand new sanitized PDF with page-level streaming raster redaction."""
    effective_mode = "HIGH_SECURITY" if (requested_mode == "HIGH_SECURITY" or ir.escalate_to_high_security) else "HYBRID"

    pages_with_pii = {c.page for c in redact_candidates if c.decision == "REDACT"}
    pages_to_raster = set(range(1, ir.page_count + 1)) if effective_mode == "HIGH_SECURITY" else (
        pages_with_pii | ir.page_has_off_crop_text
    )

    artifact = PDFRedactionArtifact(
        staging_path=staging_path,
        effective_mode=effective_mode,
        pre_encode_verified=True,
    )

    staging_path.parent.mkdir(parents=True, exist_ok=True)
    out_pdf = pikepdf.Pdf.new()

    pdfium_doc = pdfium.PdfDocument(str(src_pdf_path))
    try:
        with pikepdf.open(src_pdf_path) as src_pike:
            for p_idx in range(len(src_pike.pages)):
                page_no = p_idx + 1
                if page_no not in pages_to_raster:
                    # HYBRID clean page: copy into fresh PDF and strip to strict allowlist
                    out_pdf.pages.append(src_pike.pages[p_idx])
                    copied_page = out_pdf.pages[-1]
                    for k in list(copied_page.keys()):
                        if str(k) not in ALLOWED_PAGE_KEYS:
                            del copied_page[k]
                    artifact.copied_clean_pages.append(page_no)
                    continue

                # Streaming raster redaction for PII / escalated page
                page = pdfium_doc[p_idx]
                try:
                    width_pt, height_pt = page.get_size()
                    is_scan = ir.page_is_scanned.get(page_no, False)
                    if is_scan:
                        native_dpi = ir.page_native_dpi.get(page_no, scan_max_dpi)
                        eff_dpi = max(150, min(scan_max_dpi, native_dpi))
                    else:
                        eff_dpi = text_dpi

                    bitmap = page.render(scale=float(eff_dpi) / 72.0)
                    pil_rgb = bitmap.to_pil().convert("RGB")
                    img_rgb = np.asarray(pil_rgb, dtype=np.uint8)
                finally:
                    page.close()

                ih, iw = img_rgb.shape[:2]
                polygons = _collect_page_polygons_in_render_px(page_no, ir, redact_candidates, iw, ih)

                # Monochrome text optimization: 8-bit grayscale lossless saves ~3x size
                if not is_scan and _is_nearly_grayscale(img_rgb):
                    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
                    masked_arr, applied_polys, pre_ok = fill_polygons_black(gray, polygons, padding_px=padding_px)
                    color_mode = "L"
                else:
                    masked_arr, applied_polys, pre_ok = fill_polygons_black(img_rgb, polygons, padding_px=padding_px)
                    color_mode = "RGB"

                if not pre_ok:
                    artifact.pre_encode_verified = False

                _append_lossless_image_page(out_pdf, masked_arr, float(width_pt), float(height_pt))
                artifact.rasterized_pages[page_no] = RasterizedPageRecord(
                    page_no=page_no,
                    width_px=iw,
                    height_px=ih,
                    color_mode=color_mode,
                    applied_polygons_px=applied_polys,
                    pre_encode_verified=pre_ok,
                    dpi_used=eff_dpi,
                )

        # Strip all document-level hidden structures & metadata
        for root_key in ("/Metadata", "/Outlines", "/StructTreeRoot", "/OCProperties", "/AcroForm", "/Names", "/OpenAction", "/AA"):
            if root_key in out_pdf.Root:
                del out_pdf.Root[root_key]
        for info_key in list(out_pdf.docinfo.keys()):
            del out_pdf.docinfo[info_key]
        out_pdf.remove_unreferenced_resources()

        out_pdf.save(
            staging_path,
            linearize=False,
            object_stream_mode=pikepdf.ObjectStreamMode.generate,
        )
    finally:
        out_pdf.close()
        pdfium_doc.close()

    return artifact
