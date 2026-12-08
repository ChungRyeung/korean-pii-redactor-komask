"""Central Text Normalizer with Interval SpanMapping & OCR Digit Repair.

Guarantees exact 1:N and N:1 reverse offset mapping from normalized_text back to
raw character indices and GeometryStore IDs, eliminating per-character Pydantic
memory bloat and avoiding double-NFKC offset drift.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal, Optional

from core.document_ir.models import SourceSpan, SpanMapping, TextSegment

OCR_CHAR_REPAIR_TABLE = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "I": "1",
        "l": "1",
        "|": "1",
        "S": "5",
        "B": "8",
    }
)

# Joins hyphen-broken or digit-broken line wraps inside a paragraph block
_BROKEN_DIGIT_WRAP_RE = re.compile(r"([0-9]-?)\r?\n([0-9])")


def normalize_text_with_intervals(
    raw_text: str,
    *,
    segment_id: str,
    source_id: str,
    source_type: Literal["PDF_TEXT", "OCR", "DOCX_XML", "XLSX_CELL", "HWPX_XML", "EMBEDDED_IMG", "QR_TEXT"],
    page: int = 1,
    part_path: Optional[str] = None,
    node_id: Optional[str] = None,
    coordinate_space: Literal["PDF_PT", "IMAGE_PX", "TILE_PX", "TEXT_ONLY"] = "TEXT_ONLY",
    transform_id: Optional[str] = None,
    fallback_line_polygon: Optional[list[tuple[float, float]]] = None,
    char_geom_ids: Optional[list[Optional[int]]] = None,
    join_broken_digit_lines: bool = True,
) -> TextSegment:
    """Apply NFKC + optional broken-digit line-wrap join while emitting compressed SpanMapping runs."""
    # Step 1: Character-by-character NFKC alignment -> raw index ranges
    norm_chars: list[str] = []
    # For each norm char, store (raw_start, raw_end)
    char_raw_ranges: list[tuple[int, int]] = []

    raw_idx = 0
    raw_len = len(raw_text)
    while raw_idx < raw_len:
        ch = raw_text[raw_idx]
        # Optionally collapse \r\n -> \n as a single raw span
        if ch == "\r" and raw_idx + 1 < raw_len and raw_text[raw_idx + 1] == "\n":
            norm_chars.append("\n")
            char_raw_ranges.append((raw_idx, raw_idx + 2))
            raw_idx += 2
            continue

        # Normalize compatibility characters / full-width digits & symbols via NFKC
        nk = unicodedata.normalize("NFKC", ch)
        # Convert non-breaking/fullwidth spaces produced by NFKC to ASCII space
        if nk == "\u00a0":
            nk = " "
        for out_ch in nk:
            norm_chars.append(out_ch)
            char_raw_ranges.append((raw_idx, raw_idx + 1))
        raw_idx += 1

    norm_text = "".join(norm_chars)

    # Step 2: Optional line-break join ONLY for hyphen-broken identifiers (e.g., "900101-\n1234567")
    # Never glue arbitrary digit\ndigit lines (prevents merging date + next table row like "2023-03-21\n97204")
    if join_broken_digit_lines and "\n" in norm_text:
        joined_chars: list[str] = []
        joined_ranges: list[tuple[int, int]] = []
        i = 0
        n = len(norm_text)
        while i < n:
            if (
                norm_text[i] == "\n"
                and i >= 2
                and i + 1 < n
                and norm_text[i - 1] == "-"
                and norm_text[i - 2].isdigit()
                and norm_text[i + 1].isdigit()
            ):
                # Drop the newline after trailing hyphen; adjacent spans keep original raw indices
                i += 1
                continue
            joined_chars.append(norm_text[i])
            joined_ranges.append(char_raw_ranges[i])
            i += 1
        norm_text = "".join(joined_chars)
        char_raw_ranges = joined_ranges

    # Step 3: Compress strictly 1:1 raw index runs into Interval SpanMapping objects
    intervals: list[SpanMapping] = []
    if norm_text:
        run_norm_start = 0
        run_raw_start, run_raw_end = char_raw_ranges[0]

        for idx in range(1, len(norm_text)):
            r_start, r_end = char_raw_ranges[idx]
            cur_is_1to1 = (run_raw_end - run_raw_start) == (idx - run_norm_start)
            next_is_1to1 = (r_end - r_start) == 1
            if cur_is_1to1 and next_is_1to1 and r_start == run_raw_end:
                run_raw_end = r_end
            else:
                intervals.append(
                    SpanMapping(
                        norm_start=run_norm_start,
                        norm_end=idx,
                        sources=[
                            SourceSpan(
                                source_id=source_id,
                                part_path=part_path,
                                node_id=node_id,
                                raw_start=run_raw_start,
                                raw_end=run_raw_end,
                                coordinate_space=coordinate_space,
                                transform_id=transform_id,
                            )
                        ],
                    )
                )
                run_norm_start = idx
                run_raw_start, run_raw_end = r_start, r_end

        intervals.append(
            SpanMapping(
                norm_start=run_norm_start,
                norm_end=len(norm_text),
                sources=[
                    SourceSpan(
                        source_id=source_id,
                        part_path=part_path,
                        node_id=node_id,
                        raw_start=run_raw_start,
                        raw_end=run_raw_end,
                        coordinate_space=coordinate_space,
                        transform_id=transform_id,
                    )
                ],
            )
        )

    return TextSegment(
        segment_id=segment_id,
        source_type=source_type,
        page=page,
        raw_text=raw_text,
        normalized_text=norm_text,
        norm_to_source_spans=intervals,
        fallback_line_polygon=fallback_line_polygon,
        char_geom_ids=char_geom_ids,
    )


def make_ocr_digit_repaired_copy(normalized_text: str) -> str:
    """Create a length-preserving OCR digit-repaired copy (1:1 character index preserved).

    Only repairs characters adjacent to digits or numeric separators so Korean words
    and English letters in emails/passports are not corrupted indiscriminately.
    """
    chars = list(normalized_text)
    n = len(chars)
    for i, ch in enumerate(chars):
        if ch in ("O", "o", "I", "l", "|", "S", "B"):
            left_num = i > 0 and (chars[i - 1].isdigit() or chars[i - 1] in "-. ")
            right_num = i + 1 < n and (chars[i + 1].isdigit() or chars[i + 1] in "-. ")
            has_digit_neighbor = (i > 0 and chars[i - 1].isdigit()) or (i + 1 < n and chars[i + 1].isdigit())
            if has_digit_neighbor and (left_num or right_num):
                chars[i] = ch.translate(OCR_CHAR_REPAIR_TABLE)
    return "".join(chars)
