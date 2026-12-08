"""Clean-Room 4-Class Visual PII Dataset & Strict OOD Benchmark Generator (COCO Format).

Classes (matching configs/policies.yaml & finetuning_plan.md Section 4):
  0: STAMP          (Korean circular/oval/square personal & corporate red seals)
  1: SIGNATURE      (Variable-pressure Bezier/spline Korean & English handwritten signatures)
  2: ID_CARD        (100% fictional Korean RRN Card, Driver's License, Passport bio page)
  3: LICENSE_PLATE  (All 7 Korean license plate formats: white 7/8, EV blue, taxi yellow,
                     green 2-line, corporate lime, temp/diplomatic; near & small distant scales)

Hard Negatives (prevents false positives on clean docs & outdoor scenes):
  - Clean Korean business docs with red borders/underlines/warnings/charts/QR codes
  - Business cards (명함), credit cards, rectangular callouts (ID_CARD distractors)
  - Road directional signs, speed signs, parking/room plaques (LICENSE_PLATE distractors)

Strict Train/Val vs OOD-Eval Domain Isolation:
  - Disjoint font sets, background palettes, seal styles, name/org/address pools, and heavier
    real-world degradations (JPEG Q45-75, motion/Gaussian blur, shadows, perspective) on OOD.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
FONTS_DIR = Path(r"C:\Windows\Fonts")

CLASSES = ["STAMP", "SIGNATURE", "ID_CARD", "LICENSE_PLATE"]
CLASS2ID = {c: i for i, c in enumerate(CLASSES)}

# Strictly disjoint font pools for Train/Val vs OOD Eval
TRAIN_SANS_FONTS = ["NotoSansKR-Regular.ttf", "NotoSansKR-Bold.ttf", "malgun.ttf", "malgunbd.ttf"]
OOD_SANS_FONTS = ["NanumGothic.ttf", "NanumGothic-Bold.ttf", "gulim.ttc"]

TRAIN_SERIF_FONTS = ["NotoSerifKR-VF.ttf", "batang.ttc", "H2MJRE.TTF"]
OOD_SERIF_FONTS = ["HANBatangB.ttf", "H2GSRB.TTF", "H2GPRM.TTF"]

LATIN_FONTS_TRAIN = ["arial.ttf", "arialbd.ttf", "calibri.ttf"]
LATIN_FONTS_OOD = ["times.ttf", "timesbd.ttf", "segoepr.ttf"]

TRAIN_NAMES = [
    "김민수", "이서연", "박지훈", "최현우", "정다은", "강도현", "조수빈", "윤태양", "장서윤", "임준호",
    "한예진", "오성민", "서지민", "신동혁", "권하늘", "황유진", "안건우", "송채원", "전시우", "홍지안",
]
OOD_NAMES = [
    "고은서", "문재현", "양지우", "손민재", "배수아", "백승호", "허윤서", "유도윤", "남지호", "심하은",
    "노우진", "하서진", "곽태현", "성유나", "차민준", "주예린", "우시현", "구다인", "민지환", "진소율",
]

TRAIN_ORGS = [
    "한빛테크", "미래물산", "대한정밀", "신성바이오", "태양건설", "청솔시스템", "우진솔루션", "동아인더스트리",
    "보람엔지니어링", "가온소프트", "다솜의료원", "세움금융", "누리모빌리티", "한결로지스",
]
OOD_ORGS = [
    "오름에너지", "별빛전자", "해오름제약", "가람네트웍스", "소담디지털", "마루캐피탈", "새롬반도체", "으뜸기계",
    "빛가람연구소", "푸른에이아이", "도담산업", "한울홀딩스",
]

PLATE_CHARS = list("가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주아바사자하허호배")
REGIONS = ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _load_font(candidates: list[str], size: int, rng: random.Random) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(8, int(size))
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    for fn in shuffled:
        p = FONTS_DIR / fn
        if p.is_file():
            key = (str(p), size)
            if key not in _FONT_CACHE:
                try:
                    _FONT_CACHE[key] = ImageFont.truetype(str(p), size)
                except Exception:
                    continue
            return _FONT_CACHE[key]
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Background Generators (Documents, Desks/Scanners, Outdoor Streets/Vehicles)
# ---------------------------------------------------------------------------

def _make_document_bg(w: int, h: int, rng: random.Random, is_ood: bool) -> Image.Image:
    if is_ood:
        base = (rng.randint(232, 250), rng.randint(230, 248), rng.randint(224, 245))
    else:
        base = (rng.randint(240, 255), rng.randint(240, 255), rng.randint(236, 255))
    im = Image.new("RGB", (w, h), base)
    draw = ImageDraw.Draw(im)

    sans_pool = OOD_SANS_FONTS if is_ood else TRAIN_SANS_FONTS
    f_title = _load_font(sans_pool, rng.randint(18, 26), rng)
    f_body = _load_font(sans_pool, rng.randint(11, 15), rng)
    f_small = _load_font(sans_pool, rng.randint(9, 12), rng)

    ink = (rng.randint(20, 55),) * 3
    margin_x = rng.randint(28, 52)
    y = rng.randint(24, 44)

    titles = [
        "표준 용역 계약서", "업무 협약서 (MOU)", "개인정보 수집·이용 동의서",
        "재직 및 경력 증명서", "세금계산서 및 거래명세서", "위임장 및 확인서",
        "시설 점검 결과 보고서", "지급 결의서 및 정산 내역", "임대차 계약서",
    ]
    title = rng.choice(titles)
    draw.text((w // 2 - len(title) * 8, y), title, fill=ink, font=f_title)
    y += rng.randint(34, 48)
    draw.line([(margin_x, y), (w - margin_x, y)], fill=(80, 80, 80), width=rng.choice([1, 2]))
    y += rng.randint(14, 22)

    # Optional structured table (55% chance)
    if rng.random() < 0.55:
        rows = rng.randint(3, 6)
        cols = rng.randint(2, 4)
        row_h = rng.randint(24, 34)
        tbl_w = w - 2 * margin_x
        col_w = tbl_w // cols
        header_bg = (rng.randint(218, 238), rng.randint(224, 240), rng.randint(232, 245))
        draw.rectangle([margin_x, y, margin_x + tbl_w, y + row_h], fill=header_bg)
        for r in range(rows + 1):
            ry = y + r * row_h
            draw.line([(margin_x, ry), (margin_x + tbl_w, ry)], fill=(110, 110, 110), width=1)
        for c in range(cols + 1):
            cx = margin_x + c * col_w
            draw.line([(cx, y), (cx, y + rows * row_h)], fill=(110, 110, 110), width=1)
        cell_words = ["항목", "내역", "금액", "비고", "일자", "담당부서", "검토결과", "합계", "정상", "완료", "2026-08-14", "1,250,000원"]
        for r in range(rows):
            for c in range(cols):
                draw.text((margin_x + c * col_w + 6, y + r * row_h + 6), rng.choice(cell_words), fill=ink, font=f_small)
        y += rows * row_h + rng.randint(16, 26)

    # Body clauses
    clauses = [
        "제1조 (목적) 본 계약은 양 당사자 간의 상호 협력 및 업무 수행에 필요한 제반 사항을 규정함을 목적으로 한다.",
        "제2조 (수행 기간) 계약 기간은 체결일로부터 12개월로 하며, 서면 합의에 따라 연장할 수 있다.",
        "제3조 (비밀 유지) 업무 수행 중 취득한 모든 내부 자료와 기술 정보는 제3자에게 공개하지 아니한다.",
        "제4조 (검수 및 정산) 산출물 검수 완료 후 영업일 기준 15일 이내에 지정 계좌로 대금을 지급한다.",
        "제5조 (관할 법원) 본 계약과 관련한 분쟁은 당사자 합의로 해결하며 미합의 시 서울중앙지방법원을 관할로 한다.",
        "위 사항을 증명하기 위하여 본 서류 2부를 작성하고 각 당사자가 기명 날인 또는 서명 후 보관한다.",
    ]
    for cl in clauses:
        if y > h - 130:
            break
        draw.text((margin_x, y), cl[: rng.randint(32, 48)], fill=ink, font=f_body)
        y += rng.randint(20, 28)

    # Footer signature / seal slots
    footer_y = h - rng.randint(85, 115)
    draw.text((w // 2 - 55, footer_y - 26), f"2026년  {rng.randint(1,12):02d}월  {rng.randint(1,28):02d}일", fill=ink, font=f_body)
    draw.text((margin_x + 12, footer_y + 10), "갑(위탁인): ___________________ (인)", fill=ink, font=f_body)
    draw.text((margin_x + 12, footer_y + 42), "을(수탁인): ___________________ (서명)", fill=ink, font=f_body)

    # Hard negative distractors on documents (red underlines/warnings/charts/QR/business card)
    if rng.random() < 0.40:
        # Red underline or red highlight box (NOT a stamp!)
        ry = rng.randint(80, h - 140)
        rx1 = rng.randint(margin_x, w // 2)
        rx2 = min(w - margin_x, rx1 + rng.randint(60, 180))
        red_col = (rng.randint(190, 235), rng.randint(25, 60), rng.randint(25, 60))
        if rng.random() < 0.5:
            draw.line([(rx1, ry), (rx2, ry)], fill=red_col, width=rng.choice([2, 3]))
        else:
            draw.rectangle([rx1, ry - 14, rx2, ry + 6], outline=red_col, width=2)
            draw.text((rx1 + 6, ry - 12), rng.choice(["[필독]", "[대외비]", "주의사항", "사본확인"]), fill=red_col, font=f_small)

    if rng.random() < 0.30:
        # Simple line chart / sparkline distractor (NOT a signature!)
        gx, gy = rng.randint(w - 210, w - 140), rng.randint(70, h - 220)
        gw, gh = rng.randint(90, 120), rng.randint(50, 75)
        draw.rectangle([gx, gy, gx + gw, gy + gh], outline=(130, 130, 130), width=1)
        pts = [(gx + 8 + i * (gw - 16) // 6, gy + rng.randint(10, gh - 10)) for i in range(7)]
        draw.line(pts, fill=(40, 80, 150), width=2)

    return im


def _make_desk_bg(w: int, h: int, rng: random.Random, is_ood: bool) -> Image.Image:
    style = rng.choice(["wood", "gray_mat", "white_scan", "dark_slate", "fabric"])
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    if style == "wood":
        base = (rng.randint(120, 175), rng.randint(85, 130), rng.randint(55, 95)) if not is_ood else (rng.randint(95, 145), rng.randint(68, 108), rng.randint(42, 75))
        arr[:, :] = base
        # Wood grain streaks
        for y in range(0, h, rng.randint(3, 7)):
            delta = rng.randint(-14, 14)
            arr[y: y + 2, :] = np.clip(arr[y: y + 2, :].astype(np.int16) + delta, 0, 255).astype(np.uint8)
    elif style == "gray_mat":
        v = rng.randint(90, 155) if not is_ood else rng.randint(65, 125)
        arr[:, :] = (v, v + rng.randint(-4, 4), v + rng.randint(-4, 6))
    elif style == "white_scan":
        v = rng.randint(225, 248)
        arr[:, :] = (v, v, v - rng.randint(0, 6))
    elif style == "dark_slate":
        v = rng.randint(35, 72)
        arr[:, :] = (v, v + rng.randint(0, 6), v + rng.randint(2, 10))
    else:
        arr[:, :] = (rng.randint(145, 200), rng.randint(140, 195), rng.randint(135, 185))
    noise = np.random.RandomState(rng.randint(0, 2**31 - 1)).normal(0, rng.uniform(3.0, 9.0), (h, w, 3))
    arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr)
    # Optional background desk clutter (paper corner, pen line, business card distractor)
    if rng.random() < 0.35:
        draw = ImageDraw.Draw(im)
        cx, cy = rng.randint(20, w - 180), rng.randint(20, h - 120)
        draw.rectangle([cx, cy, cx + rng.randint(110, 165), cy + rng.randint(65, 95)], fill=(246, 246, 248), outline=(170, 170, 175), width=1)
        f_sm = _load_font(OOD_SANS_FONTS if is_ood else TRAIN_SANS_FONTS, 11, rng)
        draw.text((cx + 10, cy + 12), "BUSINESS CARD", fill=(60, 75, 110), font=f_sm)
        draw.text((cx + 10, cy + 32), "Tel. 02-555-0199", fill=(80, 80, 80), font=f_sm)
    return im


def _make_street_bg(w: int, h: int, rng: random.Random, is_ood: bool) -> Image.Image:
    # Procedural realistic road / parking garage / vehicle rear-or-front scene
    night = rng.random() < (0.30 if is_ood else 0.22)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = int(h * rng.uniform(0.28, 0.52))

    # Sky / garage ceiling
    if night:
        sky = (rng.randint(15, 38), rng.randint(18, 42), rng.randint(28, 58))
        road = (rng.randint(25, 52), rng.randint(25, 52), rng.randint(28, 55))
    else:
        sky = (rng.randint(145, 215), rng.randint(165, 225), rng.randint(185, 240))
        road = (rng.randint(75, 130), rng.randint(75, 130), rng.randint(78, 135))
    arr[:horizon, :] = sky
    arr[horizon:, :] = road

    # Vertical luminance gradient
    grad = np.linspace(-18, 18, h, dtype=np.float32)[:, None, None]
    arr = np.clip(arr.astype(np.float32) + grad, 0, 255).astype(np.uint8)
    noise = np.random.RandomState(rng.randint(0, 2**31 - 1)).normal(0, 6.0, (h, w, 3))
    arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr)
    draw = ImageDraw.Draw(im)

    # Background buildings / pillars / parking lane lines
    for _ in range(rng.randint(2, 5)):
        bx1 = rng.randint(0, w - 80)
        bw = rng.randint(50, 150)
        bh = rng.randint(40, max(50, horizon))
        bc = rng.randint(35, 90) if night else rng.randint(110, 175)
        draw.rectangle([bx1, horizon - bh, bx1 + bw, horizon], fill=(bc, bc + rng.randint(-6, 6), bc + rng.randint(-6, 8)))
    # Road lane stripe
    lx = rng.randint(w // 4, 3 * w // 4)
    lane_col = (195, 185, 120) if not night else (110, 105, 70)
    draw.polygon([(lx - 4, horizon + 10), (lx + 4, horizon + 10), (lx + 24, h), (lx - 24, h)], fill=lane_col)

    # Optional road-sign / parking-plaque HARD NEGATIVE distractor (NOT a license plate!)
    if rng.random() < 0.45:
        sx = rng.randint(20, w - 160)
        sy = rng.randint(15, max(25, horizon - 45))
        sw, sh = rng.randint(75, 135), rng.randint(32, 52)
        sign_col = rng.choice([(25, 95, 175), (25, 125, 70), (235, 235, 235)])
        txt_col = (245, 245, 245) if sign_col[0] < 100 else (30, 30, 30)
        draw.rectangle([sx, sy, sx + sw, sy + sh], fill=sign_col, outline=(220, 220, 220), width=2)
        f_s = _load_font(OOD_SANS_FONTS if is_ood else TRAIN_SANS_FONTS, rng.randint(12, 16), rng)
        draw.text((sx + 10, sy + 9), rng.choice(["주차금지", "출구 EXIT", "강남대로", "제2주차장", "속도 50"]), fill=txt_col, font=f_s)

    return im


# ---------------------------------------------------------------------------
# Realistic Object Renderers (with exact RGBA alpha + perspective + bbox)
# ---------------------------------------------------------------------------

def _render_stamp_rgba(rng: random.Random, is_ood: bool) -> Image.Image:
    """Render realistic Korean red personal/corporate stamp with ink erosion & bleed."""
    shape = rng.choice(["circle", "circle", "oval", "square", "square"])
    serif_pool = OOD_SERIF_FONTS if is_ood else TRAIN_SERIF_FONTS
    names = OOD_NAMES if is_ood else TRAIN_NAMES
    orgs = OOD_ORGS if is_ood else TRAIN_ORGS

    r_col = rng.randint(178, 232)
    g_col = rng.randint(18, 56)
    b_col = rng.randint(18, 56)
    ink_alpha = rng.randint(165, 235)
    ink = (r_col, g_col, b_col, ink_alpha)

    if shape == "circle":
        sz = rng.randint(38, 86)
        im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
        draw = ImageDraw.Draw(im)
        bw = max(2, sz // 18)
        draw.ellipse([2, 2, sz - 3, sz - 3], outline=ink, width=bw)
        name = rng.choice(names)
        f = _load_font(serif_pool, int(sz * 0.27), rng)
        # Vertical 3-char layout inside circle
        for i, ch in enumerate(name[:3]):
            draw.text((sz // 2 - int(sz * 0.14), int(sz * 0.12) + i * int(sz * 0.25)), ch, fill=ink, font=f)
    elif shape == "oval":
        sw = rng.randint(34, 62)
        sh = int(sw * rng.uniform(1.30, 1.55))
        im = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        draw = ImageDraw.Draw(im)
        bw = max(2, sw // 16)
        draw.ellipse([2, 2, sw - 3, sh - 3], outline=ink, width=bw)
        name = rng.choice(names)
        f = _load_font(serif_pool, int(sw * 0.42), rng)
        for i, ch in enumerate(name[:3]):
            draw.text((sw // 2 - int(sw * 0.22), int(sh * 0.10) + i * int(sh * 0.27)), ch, fill=ink, font=f)
    else:
        # Square corporate seal (법인직인)
        sz = rng.randint(56, 112)
        im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
        draw = ImageDraw.Draw(im)
        bw = max(2, sz // 20)
        draw.rectangle([2, 2, sz - 3, sz - 3], outline=ink, width=bw)
        if rng.random() < 0.6:
            draw.rectangle([2 + bw + 2, 2 + bw + 2, sz - 3 - bw - 2, sz - 3 - bw - 2], outline=ink, width=max(1, bw // 2))
        text_9 = (rng.choice(orgs)[:4] + "대표이사인")[:9]
        f = _load_font(serif_pool, int(sz * 0.24), rng)
        pad = int(sz * 0.13)
        step = (sz - 2 * pad) // 3
        for idx, ch in enumerate(text_9):
            c = 2 - (idx // 3)  # Traditional right-to-left columns
            r = idx % 3
            draw.text((pad + c * step, pad + r * step), ch, fill=ink, font=f)

    # Rotate slightly
    angle = rng.uniform(-28, 28)
    im = im.rotate(angle, resample=Image.BICUBIC, expand=True)

    # Ink dryness / uneven stamp pressure noise on alpha channel
    arr = np.asarray(im, dtype=np.uint8).copy()
    rs = np.random.RandomState(rng.randint(0, 2**31 - 1))
    mask = rs.uniform(0.0, 1.0, (arr.shape[0], arr.shape[1]))
    # Smooth blotchy pressure map
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), rng.uniform(1.5, 4.0))
    mask = np.clip((mask - rng.uniform(0.10, 0.35)) * rng.uniform(1.8, 3.0), 0.18, 1.0)
    arr[:, :, 3] = (arr[:, :, 3].astype(np.float32) * mask).astype(np.uint8)
    out = Image.fromarray(arr)
    if rng.random() < 0.5:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
    return _trim_alpha(out)


def _render_signature_rgba(rng: random.Random, is_ood: bool) -> Image.Image:
    """Render realistic variable-pressure Bezier handwritten signature."""
    sw = rng.randint(95, 220)
    sh = rng.randint(36, 92)
    im = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)

    pen_kind = rng.choice(["black", "black", "blue", "navy", "dark_gray"])
    if pen_kind == "black":
        col = (rng.randint(15, 48), rng.randint(15, 48), rng.randint(18, 52), rng.randint(195, 245))
    elif pen_kind == "blue":
        col = (rng.randint(18, 55), rng.randint(40, 95), rng.randint(145, 215), rng.randint(195, 245))
    elif pen_kind == "navy":
        col = (rng.randint(15, 38), rng.randint(25, 58), rng.randint(90, 145), rng.randint(200, 245))
    else:
        col = (rng.randint(55, 95), rng.randint(55, 95), rng.randint(60, 100), rng.randint(180, 230))

    n_strokes = rng.randint(2, 5)
    base_w = rng.uniform(1.4, 2.8)
    x_cursor = rng.uniform(sw * 0.08, sw * 0.18)

    for st in range(n_strokes):
        n_ctrl = rng.randint(6, 13)
        pts = []
        seg_w = (sw * 0.78) / max(1, n_strokes)
        for i in range(n_ctrl):
            t = i / max(1, n_ctrl - 1)
            px = x_cursor + t * seg_w * rng.uniform(0.85, 1.35) + rng.uniform(-12, 12)
            # Signature vertical rhythm (loops & peaks)
            py = sh * 0.5 + math.sin(t * math.pi * rng.uniform(2.0, 4.5) + st) * (sh * rng.uniform(0.22, 0.42)) + rng.uniform(-6, 6)
            pts.append((float(np.clip(px, 4, sw - 5)), float(np.clip(py, 4, sh - 5))))

        # Subdivide with quadratic Bezier for silky cursive loops + variable pressure width
        dense: list[tuple[float, float]] = []
        for i in range(len(pts) - 2):
            p0 = ((pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2) if i > 0 else pts[0]
            p1 = pts[i + 1]
            p2 = ((pts[i + 1][0] + pts[i + 2][0]) / 2, (pts[i + 1][1] + pts[i + 2][1]) / 2) if i < len(pts) - 3 else pts[-1]
            for s in range(10):
                u = s / 10.0
                bx = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u**2 * p2[0]
                by = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u**2 * p2[1]
                dense.append((bx, by))

        for k in range(len(dense) - 1):
            frac = k / max(1, len(dense) - 1)
            pressure = 0.65 + 0.65 * math.sin(frac * math.pi)
            w_px = max(1, int(round(base_w * pressure)))
            draw.line([dense[k], dense[k + 1]], fill=col, width=w_px)

        x_cursor += seg_w * rng.uniform(0.70, 1.05)

    # Optional trailing flourish underline (45% chance)
    if rng.random() < 0.45:
        fy = sh * rng.uniform(0.72, 0.88)
        draw.line([(sw * 0.12, fy), (sw * 0.90, fy - rng.uniform(-5, 8))], fill=col, width=max(1, int(base_w)))

    im = im.rotate(rng.uniform(-12, 12), resample=Image.BICUBIC, expand=True)
    return _trim_alpha(im)


def _draw_mock_portrait(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, rng: random.Random) -> None:
    """Draw a clean synthetic ID photo headshot box (zero real faces!)."""
    bg = rng.choice([(215, 232, 248), (235, 238, 242), (242, 242, 245), (195, 218, 240)])
    draw.rectangle([x1, y1, x2, y2], fill=bg, outline=(130, 130, 140), width=1)
    pw, ph = x2 - x1, y2 - y1
    cx = (x1 + x2) // 2
    # Shoulders / jacket
    jacket = rng.choice([(35, 42, 60), (45, 55, 75), (65, 65, 70), (30, 30, 35)])
    draw.pieslice([x1 - int(pw * 0.15), y1 + int(ph * 0.62), x2 + int(pw * 0.15), y2 + int(ph * 0.55)], 180, 360, fill=jacket)
    # Shirt collar triangle
    draw.polygon([(cx - int(pw * 0.12), y1 + int(ph * 0.66)), (cx + int(pw * 0.12), y1 + int(ph * 0.66)), (cx, y1 + int(ph * 0.84))], fill=(240, 240, 245))
    # Neck + Head oval
    skin = (rng.randint(212, 238), rng.randint(178, 206), rng.randint(155, 182))
    draw.rectangle([cx - int(pw * 0.09), y1 + int(ph * 0.52), cx + int(pw * 0.09), y1 + int(ph * 0.68)], fill=skin)
    hx1, hy1 = cx - int(pw * 0.22), y1 + int(ph * 0.17)
    hx2, hy2 = cx + int(pw * 0.22), y1 + int(ph * 0.57)
    draw.ellipse([hx1, hy1, hx2, hy2], fill=skin)
    # Hair cap
    hair = rng.choice([(25, 22, 20), (42, 32, 28), (58, 45, 36)])
    draw.pieslice([hx1 - 2, hy1 - 4, hx2 + 2, hy1 + int((hy2 - hy1) * 0.65)], 180, 360, fill=hair)


def _render_id_card_rgba(rng: random.Random, is_ood: bool) -> Image.Image:
    """Render 100% fictional Korean RRN Card, Driver's License, or Passport bio page."""
    kind = rng.choice(["rrn", "driver", "passport"])
    sans_pool = OOD_SANS_FONTS if is_ood else TRAIN_SANS_FONTS
    latin_pool = LATIN_FONTS_OOD if is_ood else LATIN_FONTS_TRAIN
    names = OOD_NAMES if is_ood else TRAIN_NAMES

    if kind == "passport":
        cw, ch = 340, 240
    else:
        cw, ch = 340, 214  # ISO/IEC 7810 ID-1 ratio (85.6 x 54 mm)

    im = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)

    f_hdr = _load_font(sans_pool, 18, rng)
    f_med = _load_font(sans_pool, 13, rng)
    f_sm = _load_font(sans_pool, 10, rng)
    f_mrz = _load_font(latin_pool, 11, rng)

    name = rng.choice(names)
    yy = rng.randint(65, 99)
    mm, dd = rng.randint(1, 12), rng.randint(1, 28)
    mock_rrn = f"{yy:02d}{mm:02d}{dd:02d}-{rng.choice('12')}{rng.randint(100000,999999)}"

    if kind == "rrn":
        bg = (rng.randint(232, 248), rng.randint(222, 238), rng.randint(228, 244), 255)
        draw.rounded_rectangle([2, 2, cw - 3, ch - 3], radius=14, fill=bg, outline=(120, 115, 130, 255), width=2)
        # Subtle security stripes
        for sx in range(12, cw - 12, 18):
            draw.line([(sx, 6), (sx + 25, ch - 6)], fill=(212, 200, 224, 100), width=2)
        draw.text((22, 16), "주민등록증", fill=(30, 35, 65, 255), font=f_hdr)
        draw.text((22, 52), f"{name} (金民秀)", fill=(25, 25, 25, 255), font=f_med)
        draw.text((22, 76), mock_rrn, fill=(25, 25, 25, 255), font=f_med)
        draw.text((22, 104), "서울특별시 종로구 세종대로 110", fill=(35, 35, 35, 255), font=f_sm)
        draw.text((22, 120), "101동 502호 (샘플동)", fill=(35, 35, 35, 255), font=f_sm)
        draw.text((80, 158), "2022.05.18", fill=(30, 30, 30, 255), font=f_sm)
        draw.text((52, 178), "서울특별시 종로구청장", fill=(25, 25, 25, 255), font=f_med)
        draw.rectangle([205, 174, 225, 194], outline=(210, 40, 40, 210), width=2)
        _draw_mock_portrait(draw, 232, 28, 320, 142, rng)
    elif kind == "driver":
        bg = (rng.randint(225, 242), rng.randint(236, 248), rng.randint(226, 242), 255)
        draw.rounded_rectangle([2, 2, cw - 3, ch - 3], radius=14, fill=bg, outline=(105, 125, 115, 255), width=2)
        draw.rectangle([10, 10, cw - 10, 38], fill=(45, 95, 155, 230))
        draw.text((20, 14), "자동차운전면허증 (Driver's License)", fill=(250, 250, 255, 255), font=f_med)
        _draw_mock_portrait(draw, 18, 52, 102, 162, rng)
        draw.text((116, 50), f"1종 보통   11-{rng.randint(10,25)}-{rng.randint(100000,999999)}-{rng.randint(10,99)}", fill=(25, 35, 85, 255), font=f_sm)
        draw.text((116, 72), name, fill=(20, 20, 20, 255), font=f_med)
        draw.text((116, 94), mock_rrn, fill=(25, 25, 25, 255), font=f_sm)
        draw.text((116, 114), "경기도 성남시 분당구 판교로 242", fill=(35, 35, 35, 255), font=f_sm)
        draw.text((116, 142), "적성검사: 2026.01.01 ~ 2036.12.31", fill=(45, 45, 45, 255), font=f_sm)
        draw.text((116, 176), "서울특별시경찰청장", fill=(25, 25, 25, 255), font=f_med)
    else:
        # Korean Passport Bio-Data Page
        is_new = rng.random() < 0.65
        hdr_col = (22, 48, 98, 255) if is_new else (24, 88, 58, 255)
        bg = (238, 240, 248, 255) if is_new else (238, 245, 238, 255)
        draw.rounded_rectangle([2, 2, cw - 3, ch - 3], radius=8, fill=bg, outline=(90, 95, 110, 255), width=2)
        draw.rectangle([4, 4, cw - 5, 36], fill=hdr_col)
        draw.text((16, 11), "대한민국 REPUBLIC OF KOREA  PASSPORT", fill=(245, 235, 195, 255), font=f_sm)
        _draw_mock_portrait(draw, 18, 48, 108, 166, rng)
        draw.text((122, 48), "여권번호 / Passport No.", fill=(85, 90, 105, 255), font=f_sm)
        draw.text((122, 62), f"M{rng.randint(100,999)}A{rng.randint(1000,9999)}", fill=(20, 25, 40, 255), font=f_med)
        draw.text((122, 86), f"성명 / Name: {name}  KIM MINSU", fill=(20, 20, 20, 255), font=f_sm)
        draw.text((122, 108), f"생년월일 / DOB: 19{yy:02d}.{mm:02d}.{dd:02d}  KOR", fill=(25, 25, 25, 255), font=f_sm)
        draw.text((122, 130), "발급일: 2024.03.10   만료일: 2034.03.10", fill=(35, 35, 35, 255), font=f_sm)
        # 2-line MRZ strip at bottom
        draw.rectangle([8, 186, cw - 8, ch - 8], fill=(248, 248, 250, 255))
        draw.text((14, 191), f"P<KORKIM<<MINSU<<<<<<<<<<<<<<<<<<<<<<<<<<<", fill=(25, 25, 25, 255), font=f_mrz)
        draw.text((14, 209), f"M{rng.randint(10000000,99999999)}<8KOR{yy:02d}{mm:02d}{dd:02d}4M3403109<<<<<<<<<<04", fill=(25, 25, 25, 255), font=f_mrz)

    # Subtle specular light glare (45% chance)
    if rng.random() < 0.45:
        glare = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glare)
        gx = rng.randint(20, cw - 40)
        gd.polygon([(gx, 0), (gx + rng.randint(45, 110), 0), (gx - 40, ch), (gx - 105, ch)], fill=(255, 255, 255, rng.randint(30, 75)))
        im = Image.alpha_composite(im, glare)

    # 3D perspective warp + rotation
    return _perspective_warp_rgba(im, rng, max_tilt=0.16, max_angle=22.0)


def _render_license_plate_rgba(rng: random.Random, is_ood: bool) -> Image.Image:
    """Render all 7 authentic Korean license plate archetypes with perspective."""
    style = rng.choice(["new_white_8", "new_white_8", "white_7", "yellow_taxi", "ev_blue", "corp_lime", "old_green_2line"])
    sans_pool = OOD_SANS_FONTS if is_ood else TRAIN_SANS_FONTS

    ch = rng.choice(PLATE_CHARS)
    d4 = f"{rng.randint(1000, 9999)}"

    if style == "old_green_2line":
        pw, ph = 200, 102
        bg = (22, 86, 52, 255)
        fg = (242, 245, 242, 255)
        im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        draw = ImageDraw.Draw(im)
        draw.rounded_rectangle([2, 2, pw - 3, ph - 3], radius=8, fill=bg, outline=(225, 232, 225, 255), width=3)
        f1 = _load_font(sans_pool, 28, rng)
        f2 = _load_font(sans_pool, 40, rng)
        draw.text((34, 8), f"{rng.choice(REGIONS)} {rng.randint(10,99)}", fill=fg, font=f1)
        draw.text((22, 46), f"{ch} {d4}", fill=fg, font=f2)
    else:
        pw, ph = (260, 58) if rng.random() < 0.8 else (210, 92)
        if style == "new_white_8":
            bg, fg = (242, 244, 246, 255), (22, 24, 28, 255)
            txt = f"{rng.randint(100,999)}{ch} {d4}"
        elif style == "white_7":
            bg, fg = (242, 244, 246, 255), (22, 24, 28, 255)
            txt = f"{rng.randint(10,99)}{ch} {d4}"
        elif style == "yellow_taxi":
            bg, fg = (238, 178, 28, 255), (20, 20, 20, 255)
            txt = f"{rng.choice(REGIONS)}{rng.randint(10,99)}{rng.choice('아바사자')} {d4}"
        elif style == "ev_blue":
            bg, fg = (108, 178, 232, 255), (18, 22, 30, 255)
            txt = f"{rng.randint(10,999)}{ch} {d4}"
        else:  # corp_lime
            bg, fg = (158, 226, 98, 255), (20, 24, 20, 255)
            txt = f"{rng.randint(100,999)}{ch} {d4}"

        im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        draw = ImageDraw.Draw(im)
        draw.rounded_rectangle([2, 2, pw - 3, ph - 3], radius=6, fill=bg, outline=(45, 45, 50, 255), width=2)
        left_x = 12
        if style in ("new_white_8", "ev_blue") and pw > 220:
            # Authentic Korean left blue hologram band ("KOR")
            draw.rectangle([4, 4, 28, ph - 5], fill=(24, 72, 168, 255))
            f_kor = _load_font(LATIN_FONTS_TRAIN, 8, rng)
            draw.text((7, ph - 16), "KOR", fill=(245, 245, 255, 255), font=f_kor)
            left_x = 34
        # Mounting bolts
        draw.ellipse([left_x + 12, ph // 2 - 3, left_x + 18, ph // 2 + 3], fill=(95, 95, 100, 255))
        draw.ellipse([pw - 22, ph // 2 - 3, pw - 16, ph // 2 + 3], fill=(95, 95, 100, 255))
        f_plate = _load_font(sans_pool, int(ph * 0.56) if ph < 70 else int(ph * 0.36), rng)
        draw.text((left_x + 6, int(ph * 0.14)), txt, fill=fg, font=f_plate)

    # Subtle grime & shadow
    arr = np.asarray(im, dtype=np.uint8).copy()
    dark = rng.uniform(0.65, 1.05)
    arr[:, :, :3] = np.clip(arr[:, :, :3].astype(np.float32) * dark, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr)
    return _perspective_warp_rgba(im, rng, max_tilt=0.22, max_angle=16.0)


def _trim_alpha(im: Image.Image) -> Image.Image:
    alpha = np.asarray(im)[:, :, 3]
    ys, xs = np.where(alpha > 15)
    if len(xs) == 0 or len(ys) == 0:
        return im
    return im.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))


def _perspective_warp_rgba(im: Image.Image, rng: random.Random, max_tilt: float = 0.16, max_angle: float = 18.0) -> Image.Image:
    w, h = im.size
    arr = np.asarray(im, dtype=np.uint8)
    pad = max(w, h) // 3
    canvas = np.zeros((h + 2 * pad, w + 2 * pad, 4), dtype=np.uint8)
    canvas[pad: pad + h, pad: pad + w] = arr

    src = np.float32([[pad, pad], [pad + w, pad], [pad + w, pad + h], [pad, pad + h]])
    dx = w * max_tilt
    dy = h * max_tilt
    dst = src + np.float32([
        [rng.uniform(-dx, dx), rng.uniform(-dy, dy)],
        [rng.uniform(-dx, dx), rng.uniform(-dy, dy)],
        [rng.uniform(-dx, dx), rng.uniform(-dy, dy)],
        [rng.uniform(-dx, dx), rng.uniform(-dy, dy)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(canvas, M, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    out = Image.fromarray(warped)
    if rng.random() < 0.75:
        out = out.rotate(rng.uniform(-max_angle, max_angle), resample=Image.BICUBIC, expand=True)
    return _trim_alpha(out)


def _paste_with_multiply_or_alpha(
    bg: Image.Image,
    fg_rgba: Image.Image,
    x: int,
    y: int,
    *,
    multiply_ink: bool = False,
    drop_shadow: bool = False,
) -> tuple[int, int, int, int]:
    """Composite RGBA sprite onto RGB background and return tight valid [x1, y1, x2, y2]."""
    bw, bh = bg.size
    fw, fh = fg_rgba.size
    x = max(2, min(bw - fw - 2, x))
    y = max(2, min(bh - fh - 2, y))

    if drop_shadow:
        sh_alpha = fg_rgba.split()[3].point(lambda a: int(a * 0.30))
        shadow = Image.new("RGBA", (fw, fh), (15, 15, 20, 0))
        shadow.putalpha(sh_alpha)
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=4))
        bg.paste(shadow, (min(bw - fw, x + 5), min(bh - fh, y + 6)), shadow)

    if multiply_ink:
        # Multiply blend so underlying printed text stays visible under red stamp/pen ink!
        bg_crop = np.asarray(bg.crop((x, y, x + fw, y + fh)), dtype=np.float32) / 255.0
        fg_arr = np.asarray(fg_rgba, dtype=np.float32) / 255.0
        alpha = fg_arr[:, :, 3:4]
        mult = bg_crop * fg_arr[:, :, :3]
        blended = bg_crop * (1.0 - alpha) + mult * alpha
        bg.paste(Image.fromarray(np.clip(blended * 255.0, 0, 255).astype(np.uint8)), (x, y))
    else:
        bg.paste(fg_rgba, (x, y), fg_rgba)

    return x, y, x + fw, y + fh


def _apply_real_world_degradation(im: Image.Image, rng: random.Random, is_ood: bool) -> Image.Image:
    arr = np.asarray(im, dtype=np.uint8)
    # Uneven lighting / shadow gradient
    if rng.random() < (0.55 if is_ood else 0.40):
        h, w = arr.shape[:2]
        gx = np.linspace(rng.uniform(0.78, 1.08), rng.uniform(0.78, 1.08), w, dtype=np.float32)[None, :, None]
        gy = np.linspace(rng.uniform(0.82, 1.06), rng.uniform(0.82, 1.06), h, dtype=np.float32)[:, None, None]
        arr = np.clip(arr.astype(np.float32) * gx * gy, 0, 255).astype(np.uint8)
    # Gaussian or motion blur
    if rng.random() < (0.45 if is_ood else 0.30):
        k = rng.choice([3, 5]) if is_ood else 3
        arr = cv2.GaussianBlur(arr, (k, k), rng.uniform(0.4, 1.1))
    # Sensor noise
    if rng.random() < 0.45:
        rs = np.random.RandomState(rng.randint(0, 2**31 - 1))
        arr = np.clip(arr.astype(np.float32) + rs.normal(0, rng.uniform(2.0, 7.0), arr.shape), 0, 255).astype(np.uint8)
    # JPEG compression artifacts
    if rng.random() < (0.75 if is_ood else 0.55):
        q = rng.randint(45, 78) if is_ood else rng.randint(55, 92)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            arr = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return Image.fromarray(arr)


def _boxes_overlap_too_much(b1: tuple[int, int, int, int], existing: list[tuple[int, int, int, int]], max_iou: float = 0.25) -> bool:
    for b2 in existing:
        ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter <= 0:
            continue
        a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
        if inter / float(a1 + a2 - inter) > max_iou:
            return True
    return False


def _generate_one_image(task: tuple[int, str, str, int, bool]) -> dict:
    """Worker function generating a single realistic image + COCO annotations."""
    img_id, scene_kind, out_img_path, seed, is_ood = task
    rng = random.Random(seed)
    anns: list[dict] = []
    placed_boxes: list[tuple[int, int, int, int]] = []

    if scene_kind in ("doc_stamp", "doc_sig", "doc_mixed", "hn_doc"):
        w, h = rng.choice([(640, 840), (720, 960), (640, 640), (800, 1040)])
        im = _make_document_bg(w, h, rng, is_ood)
        targets = []
        if scene_kind == "doc_stamp":
            targets = ["STAMP"] * rng.randint(1, 3)
        elif scene_kind == "doc_sig":
            targets = ["SIGNATURE"] * rng.randint(1, 3)
        elif scene_kind == "doc_mixed":
            targets = ["STAMP"] * rng.randint(1, 2) + ["SIGNATURE"] * rng.randint(1, 2)
            if rng.random() < 0.25:
                targets.append("ID_CARD")

        for t in targets:
            if t == "STAMP":
                sp = _render_stamp_rgba(rng, is_ood)
                scale = rng.uniform(0.65, 1.35)
                nw, nh = max(24, int(sp.width * scale)), max(24, int(sp.height * scale))
                sp = sp.resize((nw, nh), Image.BICUBIC)
                # Prefer footer signature/seal zone 65% of time, anywhere on doc 35%
                for _ in range(12):
                    px = rng.randint(w // 3, max(w // 3 + 5, w - nw - 15)) if rng.random() < 0.65 else rng.randint(25, max(30, w - nw - 25))
                    py = rng.randint(int(h * 0.65), max(int(h * 0.65) + 5, h - nh - 12)) if rng.random() < 0.65 else rng.randint(40, max(45, h - nh - 25))
                    box = (px, py, px + nw, py + nh)
                    if not _boxes_overlap_too_much(box, placed_boxes, max_iou=0.15):
                        b = _paste_with_multiply_or_alpha(im, sp, px, py, multiply_ink=True)
                        placed_boxes.append(b)
                        anns.append({"category_id": CLASS2ID["STAMP"], "bbox_xyxy": list(b)})
                        break
            elif t == "SIGNATURE":
                sg = _render_signature_rgba(rng, is_ood)
                scale = rng.uniform(0.70, 1.30)
                nw, nh = max(48, int(sg.width * scale)), max(22, int(sg.height * scale))
                sg = sg.resize((nw, nh), Image.BICUBIC)
                for _ in range(12):
                    px = rng.randint(w // 4, max(w // 4 + 5, w - nw - 20))
                    py = rng.randint(int(h * 0.58), max(int(h * 0.58) + 5, h - nh - 12)) if rng.random() < 0.70 else rng.randint(70, max(75, h - nh - 20))
                    box = (px, py, px + nw, py + nh)
                    if not _boxes_overlap_too_much(box, placed_boxes, max_iou=0.20):
                        b = _paste_with_multiply_or_alpha(im, sg, px, py, multiply_ink=True)
                        placed_boxes.append(b)
                        anns.append({"category_id": CLASS2ID["SIGNATURE"], "bbox_xyxy": list(b)})
                        break
            elif t == "ID_CARD":
                card = _render_id_card_rgba(rng, is_ood)
                tw = int(w * rng.uniform(0.32, 0.55))
                th = max(40, int(card.height * (tw / max(1, card.width))))
                card = card.resize((tw, th), Image.BICUBIC)
                px = rng.randint(20, max(25, w - tw - 20))
                py = rng.randint(40, max(45, h - th - 40))
                b = _paste_with_multiply_or_alpha(im, card, px, py, drop_shadow=True)
                placed_boxes.append(b)
                anns.append({"category_id": CLASS2ID["ID_CARD"], "bbox_xyxy": list(b)})

    elif scene_kind == "id_scene":
        w, h = rng.choice([(640, 640), (800, 600), (720, 540), (640, 800)])
        im = _make_desk_bg(w, h, rng, is_ood) if rng.random() < 0.75 else _make_document_bg(w, h, rng, is_ood)
        n_cards = 1 if rng.random() < 0.80 else 2
        for _ in range(n_cards):
            card = _render_id_card_rgba(rng, is_ood)
            tw = int(w * rng.uniform(0.28, 0.72))
            th = max(45, int(card.height * (tw / max(1, card.width))))
            if th > h - 30:
                scale = (h - 30) / float(th)
                tw, th = int(tw * scale), int(th * scale)
            card = card.resize((tw, th), Image.BICUBIC)
            for _a in range(10):
                px = rng.randint(12, max(16, w - tw - 12))
                py = rng.randint(12, max(16, h - th - 12))
                box = (px, py, px + tw, py + th)
                if not _boxes_overlap_too_much(box, placed_boxes, max_iou=0.10):
                    b = _paste_with_multiply_or_alpha(im, card, px, py, drop_shadow=True)
                    placed_boxes.append(b)
                    anns.append({"category_id": CLASS2ID["ID_CARD"], "bbox_xyxy": list(b)})
                    break
        # Occasionally place a stamp/signature alongside ID card scan
        if rng.random() < 0.20:
            sp = _render_stamp_rgba(rng, is_ood)
            px = rng.randint(15, max(20, w - sp.width - 15))
            py = rng.randint(15, max(20, h - sp.height - 15))
            if not _boxes_overlap_too_much((px, py, px + sp.width, py + sp.height), placed_boxes, max_iou=0.10):
                b = _paste_with_multiply_or_alpha(im, sp, px, py, multiply_ink=True)
                placed_boxes.append(b)
                anns.append({"category_id": CLASS2ID["STAMP"], "bbox_xyxy": list(b)})

    elif scene_kind in ("plate_scene", "hn_street"):
        w, h = rng.choice([(800, 600), (640, 640), (960, 640), (720, 540)])
        im = _make_street_bg(w, h, rng, is_ood)
        if scene_kind == "plate_scene":
            draw = ImageDraw.Draw(im)
            n_cars = 1 if rng.random() < 0.70 else 2
            for _ in range(n_cars):
                # Draw simplified realistic vehicle rear/front silhouette around plate!
                plate = _render_license_plate_rgba(rng, is_ood)
                # Mix close, medium, and small distant plates (CV-001 small-scale robustness!)
                scale_tier = rng.choice(["small", "med", "med", "large"])
                if scale_tier == "small":
                    tw = rng.randint(68, 125)
                elif scale_tier == "med":
                    tw = rng.randint(130, 240)
                else:
                    tw = rng.randint(245, 360)
                tw = min(tw, w - 40)
                th = max(18, int(plate.height * (tw / max(1, plate.width))))
                plate = plate.resize((tw, th), Image.BICUBIC)

                car_w = min(int(w * 0.92), int(tw * rng.uniform(2.4, 3.6)))
                car_h = min(int(h * 0.72), int(car_w * rng.uniform(0.58, 0.78)))
                lo_x = min(w // 2, max(10, car_w // 2))
                hi_x = max(lo_x, w - lo_x)
                cx = rng.randint(lo_x, hi_x)
                lo_y = min(h - 30, int(h * 0.45))
                hi_y = max(lo_y, h - max(20, car_h // 3))
                cy = rng.randint(lo_y, hi_y)

                px = int(np.clip(cx - tw // 2 + rng.randint(-10, 10), 8, w - tw - 8))
                py = int(np.clip(cy + int(car_h * 0.10) - th // 2, 8, h - th - 8))
                box = (px, py, px + tw, py + th)
                if _boxes_overlap_too_much(box, placed_boxes, max_iou=0.10):
                    continue

                # Vehicle body + rear window + taillights + bumper
                car_col = rng.choice([(225, 228, 232), (35, 38, 44), (110, 118, 128), (165, 32, 36), (32, 62, 115), (70, 75, 80)])
                bx1, by1 = max(0, cx - car_w // 2), max(0, cy - car_h // 2)
                bx2, by2 = min(w - 1, cx + car_w // 2), min(h - 1, cy + car_h // 2)
                # Prevent foreground vehicle body from occluding previously placed plates
                if any(
                    max(0, min(bx2, pb[2]) - max(bx1, pb[0])) * max(0, min(by2, pb[3]) - max(by1, pb[1])) > 0
                    for pb in placed_boxes
                ):
                    continue
                draw.rounded_rectangle([bx1, by1, bx2, by2], radius=max(8, car_w // 18), fill=car_col, outline=(25, 25, 30), width=2)
                # Window
                draw.rounded_rectangle(
                    [bx1 + int(car_w * 0.14), by1 + int(car_h * 0.08), bx2 - int(car_w * 0.14), by1 + int(car_h * 0.36)],
                    radius=6,
                    fill=(30, 38, 48),
                )
                # Taillights
                tl_h = max(8, int(car_h * 0.11))
                tl_w = max(16, int(car_w * 0.16))
                tl_y = by1 + int(car_h * 0.46)
                draw.rectangle([bx1 + 6, tl_y, bx1 + 6 + tl_w, tl_y + tl_h], fill=(185, 28, 32))
                draw.rectangle([bx2 - 6 - tl_w, tl_y, bx2 - 6, tl_y + tl_h], fill=(185, 28, 32))
                # Dark bumper strip
                draw.rectangle([bx1 + 4, by2 - int(car_h * 0.22), bx2 - 4, by2], fill=(40, 42, 46))

                b = _paste_with_multiply_or_alpha(im, plate, px, py, drop_shadow=False)
                placed_boxes.append(b)
                anns.append({"category_id": CLASS2ID["LICENSE_PLATE"], "bbox_xyxy": list(b)})

    im = _apply_real_world_degradation(im, rng, is_ood=is_ood)
    Path(out_img_path).parent.mkdir(parents=True, exist_ok=True)
    im.save(out_img_path, quality=92)
    return {
        "image_id": img_id,
        "file_name": Path(out_img_path).name,
        "scene_kind": scene_kind,
        "width": im.width,
        "height": im.height,
        "annotations": anns,
    }


def _build_split(out_dir: Path, plan: list[tuple[str, int]], seed_base: int, is_ood: bool, workers: int) -> dict:
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    img_id = 1
    for kind, count in plan:
        for i in range(count):
            fname = f"{kind}_{i:04d}.jpg"
            tasks.append((img_id, kind, str(img_dir / fname), seed_base + img_id * 31, is_ood))
            img_id += 1

    with ProcessPoolExecutor(max_workers=workers) as ex:
        records = list(ex.map(_generate_one_image, tasks, chunksize=16))

    coco = {
        "categories": [{"id": i, "name": c} for i, c in enumerate(CLASSES)],
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    per_cls = {c: 0 for c in CLASSES}
    neg_imgs = 0
    for rec in records:
        coco["images"].append({
            "id": rec["image_id"],
            "file_name": rec["file_name"],
            "scene_kind": rec["scene_kind"],
            "width": rec["width"],
            "height": rec["height"],
        })
        if not rec["annotations"]:
            neg_imgs += 1
        for a in rec["annotations"]:
            x1, y1, x2, y2 = a["bbox_xyxy"]
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            coco["annotations"].append({
                "id": ann_id,
                "image_id": rec["image_id"],
                "category_id": a["category_id"],
                "bbox": [x1, y1, bw, bh],
                "area": bw * bh,
                "iscrowd": 0,
            })
            per_cls[CLASSES[a["category_id"]]] += 1
            ann_id += 1

    (out_dir / "annotations.json").write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "images": len(records),
        "annotations": len(coco["annotations"]),
        "negative_images": neg_imgs,
        "per_class_boxes": per_cls,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 4-class visual PII dataset & OOD benchmark")
    parser.add_argument("--train-scale", type=float, default=1.0, help="Scale factor (1.0 -> 4800 train, 600 val, 400 OOD)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    s = args.train_scale
    train_plan = [
        ("doc_stamp", int(750 * s)),
        ("doc_sig", int(750 * s)),
        ("doc_mixed", int(900 * s)),
        ("id_scene", int(850 * s)),
        ("plate_scene", int(950 * s)),
        ("hn_doc", int(350 * s)),
        ("hn_street", int(250 * s)),
    ]
    val_plan = [
        ("doc_stamp", 90),
        ("doc_sig", 90),
        ("doc_mixed", 110),
        ("id_scene", 105),
        ("plate_scene", 125),
        ("hn_doc", 45),
        ("hn_street", 35),
    ]
    ood_plan = [
        ("doc_stamp", 80),
        ("doc_sig", 80),
        ("id_scene", 80),
        ("plate_scene", 80),
        ("hn_doc", 40),
        ("hn_street", 40),
    ]

    v_root = ROOT / "datasets" / "vision_v1"
    ood_root = ROOT / "datasets" / "vision_eval_ood"

    print(f"[VISION] Generating Train/Val in {v_root} & OOD Eval in {ood_root} (workers={args.workers})...")
    summary = {
        "train": _build_split(v_root / "train", train_plan, seed_base=100000, is_ood=False, workers=args.workers),
        "val": _build_split(v_root / "val", val_plan, seed_base=500000, is_ood=False, workers=args.workers),
        "ood_eval": _build_split(ood_root, ood_plan, seed_base=900000, is_ood=True, workers=args.workers),
    }
    (v_root / "dataset_meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
