"""Clean-Room Large-Scale Phase 1 Evaluation Dataset Generator (Seeded, Reproducible).

Generates datasets/eval_v1/ matching cpu_ai_v1_2.md Section 8.3:
1. text_eval.jsonl:
   - Tier-1 (5 types, 2,400+ spans incl. full-width, partial-mask, line-wrap, OCR noise)
   - Tier-2 (14 types, 4,800+ spans: structured/labeled + unlabeled free-text split)
   - Tier-3 (6 narrative sensitive categories x 50 = 300 spans + 150 similar-topic non-PII)
   - Hard Negatives (450 non-PII distractors: orders, waybills, S/N, rep phones, tables, stopwords)
2. pdfs/ (50 realistic Korean form PDFs across 10 document templates, single & multi-page)
3. images/ (50 realistic scan/degraded/rotated/skewed/EXIF/QR images)
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import zxingcpp
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "datasets" / "eval_v1"
MALGUN_FONT = Path(r"C:\Windows\Fonts\malgun.ttf")

SURNAMES = list("김이박최정강조윤장임한오서신권황안송류전홍고문양손배백허유남심노하곽성차주우구라민진지엄채원")
GIVEN_SYLLABLES = [
    "민수", "지훈", "서연", "지현", "영희", "철수", "현우", "수빈", "동현", "유진",
    "태현", "은지", "준호", "하은", "도윤", "서윤", "시우", "지민", "예준", "수아",
    "주원", "지우", "건우", "채원", "우진", "다은", "선우", "소연", "재현", "보람",
    "승현", "혜진", "성민", "미영", "정훈", "은정", "상훈", "지혜", "경수", "나연",
]
TITLES = ["대표이사", "부사장", "상무", "이사", "본부장", "팀장", "부장", "차장", "과장", "대리", "주임", "사원", "선임", "책임", "수석"]
ORGS = [
    "(주)미래테크놀로지", "주식회사 한빛시스템", "대한전자(주)", "성우물류산업", "청솔바이오연구소",
    "세광정밀기계", "태양클라우드", "동방건설엔지니어링", "가람금융서비스", "새벽소프트웨어",
    "유니온데이터랩", "한결메디컬센터", "오름로보틱스", "다온에너지솔루션", "푸른네트웍스",
]
REGIONS_KO = ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]
REGIONS_FULL = [
    ("서울특별시", ["강남구", "서초구", "송파구", "마포구", "영등포구"]),
    ("부산광역시", ["해운대구", "수영구", "부산진구"]),
    ("인천광역시", ["연수구", "남동구", "부평구"]),
    ("경기도", ["성남시", "수원시", "용인시", "고양시"]),
    ("대전광역시", ["유성구", "서구"]),
    ("대구광역시", ["수성구", "달서구"]),
]
ROADS = ["테헤란로", "강남대로", "서초중앙로", "올림픽로", "판교역로", "중앙로", "해운대로", "센텀남대로", "월드컵북로", "봉은사로"]
APTS = ["래미안아파트", "자이아파트", "푸르지오아파트", "힐스테이트아파트", "롯데캐슬타워", "아크로빌라", "센트럴오피스텔"]
PARTIAL_ADDR_AREAS = ["서초동", "역삼동", "정자동", "판교동", "삼성동", "잠실동", "목동", "반포동", "대치동", "상암동"]
VEHICLE_CHARS = list("가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주아바사자하허호배")
BANKS = ["국민은행", "신한은행", "우리은행", "하나은행", "농협", "기업은행", "카카오뱅크", "토스뱅크", "케이뱅크", "우체국", "부산은행"]
EMAIL_DOMAINS = ["example.co.kr", "mailtest.kr", "koreanmail.net", "bizsample.com", "demo.or.kr"]
JOSAS = ["은", "는", "이", "가", "에게", "의", "과", "와", "을", "를"]


def _luhn_complete(prefix: str) -> str:
    """Append valid Luhn check digit to prefix."""
    digits = [int(c) for c in prefix] + [0]
    total = 0
    for idx, n in enumerate(reversed(digits)):
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    check = (10 - (total % 10)) % 10
    return f"{prefix}{check}"


def _rrn_legacy_check(d12: str) -> str:
    w = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
    s = sum(int(a) * b for a, b in zip(d12, w))
    return str((11 - (s % 11)) % 10)


def _fgn_legacy_check(d12: str) -> str:
    w = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
    s = sum(int(a) * b for a, b in zip(d12, w))
    return str((((11 - (s % 11)) % 10) + 2) % 10)


def _biz_valid(rng: random.Random) -> str:
    d9 = "".join(str(rng.randint(1 if i == 0 else 0, 9)) for i in range(9))
    # Avoid starting with 01
    if d9.startswith("01"):
        d9 = "2" + d9[1:]
    w = [1, 3, 7, 1, 3, 7, 1, 3, 5]
    total = sum(int(d) * wi for d, wi in zip(d9, w)) + (int(d9[8]) * 5) // 10
    d10 = (10 - (total % 10)) % 10
    return f"{d9[:3]}-{d9[3:5]}-{d9[5:]}{d10}"


def _corp_valid(rng: random.Random) -> str:
    # First 6 digits intentionally sometimes look like valid YYMMDD to stress-test CORP vs RRN!
    yy = rng.randint(10, 24)
    mm = rng.randint(1, 12)
    dd = rng.randint(1, 28)
    tail6 = f"{rng.randint(1, 4)}{rng.randint(10000, 99999)}"
    d12 = f"{yy:02d}{mm:02d}{dd:02d}{tail6}"
    w = [1, 2] * 6
    s = sum(int(a) * b for a, b in zip(d12, w))
    c = (10 - (s % 10)) % 10
    return f"{d12[:6]}-{d12[6:]}{c}"


def _to_fullwidth(s: str) -> str:
    out = []
    for ch in s:
        if "0" <= ch <= "9":
            out.append(chr(ord(ch) + 0xFEE0))
        elif ch == "-":
            out.append("－")
        else:
            out.append(ch)
    return "".join(out)


def _gen_name(rng: random.Random) -> str:
    return rng.choice(SURNAMES) + rng.choice(GIVEN_SYLLABLES)


def _gen_rrn(rng: random.Random, variant: str = "std") -> tuple[str, bool]:
    yy = rng.randint(55, 99) if rng.random() < 0.75 else rng.randint(0, 23)
    mm = rng.randint(1, 12)
    dd = rng.randint(1, 28)
    g = rng.choice("12") if yy >= 55 else rng.choice("34")
    mid5 = f"{rng.randint(0, 99999):05d}"
    d12 = f"{yy:02d}{mm:02d}{dd:02d}{g}{mid5}"
    last = _rrn_legacy_check(d12) if rng.random() < 0.5 else str(rng.randint(0, 9))
    full = f"{d12[:6]}-{d12[6:]}{last}"

    if variant == "fullwidth":
        return _to_fullwidth(full), False
    if variant == "partial":
        mask_ch = rng.choice(["*", "●", "x"])
        return f"{d12[:6]}-{g}{mask_ch * 6}", False
    if variant == "wrap":
        return f"{d12[:6]}-\n{d12[6:]}{last}", False
    if variant == "ocr_letter":
        # Corrupt one '0' -> 'O' or '1' -> 'l'
        rep = full.replace("0", "O", 1) if "0" in full else full.replace("1", "l", 1)
        return rep, True
    if variant == "ocr_baddate":
        return f"{yy:02d}19{dd:02d}-{g}{mid5}{last}", True
    if variant == "space":
        return f"{d12[:6]} {d12[6:]}{last}", False
    return full, False


def _gen_fgn(rng: random.Random, variant: str = "std") -> tuple[str, bool]:
    yy = rng.randint(60, 99)
    mm = rng.randint(1, 12)
    dd = rng.randint(1, 28)
    g = rng.choice("5678")
    mid5 = f"{rng.randint(0, 99999):05d}"
    d12 = f"{yy:02d}{mm:02d}{dd:02d}{g}{mid5}"
    last = _fgn_legacy_check(d12) if rng.random() < 0.5 else str(rng.randint(0, 9))
    full = f"{d12[:6]}-{d12[6:]}{last}"
    if variant == "fullwidth":
        return _to_fullwidth(full), False
    if variant == "ocr_letter":
        return (full.replace("0", "O", 1) if "0" in full else full.replace("1", "I", 1)), True
    return full, False


def _gen_card(rng: random.Random, kind: str) -> tuple[str, bool]:
    if kind == "visa":
        pref = "4" + "".join(str(rng.randint(0, 9)) for _ in range(14))
        d = _luhn_complete(pref)
        return f"{d[:4]}-{d[4:8]}-{d[8:12]}-{d[12:]}", False
    if kind == "mc2":
        b4 = str(rng.randint(2221, 2720))
        d = _luhn_complete(b4 + "".join(str(rng.randint(0, 9)) for _ in range(11)))
        return f"{d[:4]}-{d[4:8]}-{d[8:12]}-{d[12:]}", False
    if kind == "amex":
        b2 = rng.choice(["34", "37"])
        d = _luhn_complete(b2 + "".join(str(rng.randint(0, 9)) for _ in range(12)))
        return f"{d[:4]}-{d[4:10]}-{d[10:]}", False
    if kind == "jcb":
        b4 = str(rng.randint(3528, 3589))
        d = _luhn_complete(b4 + "".join(str(rng.randint(0, 9)) for _ in range(11)))
        return f"{d[:4]} {d[4:8]} {d[8:12]} {d[12:]}", False
    if kind == "diners":
        b4 = str(rng.randint(3000, 3059))
        d = _luhn_complete(b4 + "".join(str(rng.randint(0, 9)) for _ in range(9)))
        return f"{d[:4]}-{d[4:10]}-{d[10:]}", False
    if kind == "kr9":
        d = _luhn_complete("9" + "".join(str(rng.randint(0, 9)) for _ in range(14)))
        return f"{d[:4]}-{d[4:8]}-{d[8:12]}-{d[12:]}", False
    # OCR Luhn fail fallback
    d = _luhn_complete("4" + "".join(str(rng.randint(0, 9)) for _ in range(14)))
    bad_last = str((int(d[-1]) + 1) % 10)
    bad = d[:-1] + bad_last
    return f"{bad[:4]}-{bad[4:8]}-{bad[8:12]}-{bad[12:]}", True


def _gen_phone(rng: random.Random) -> str:
    mode = rng.choice(["010_dash", "010_space", "010_dot", "landline", "intl"])
    m4 = f"{rng.randint(1000, 9999)}"
    l4 = f"{rng.randint(1000, 9999)}"
    if mode == "010_dash":
        return f"010-{m4}-{l4}"
    if mode == "010_space":
        return f"010 {m4} {l4}"
    if mode == "010_dot":
        return f"010.{m4}.{l4}"
    if mode == "intl":
        return f"+82-10-{m4}-{l4}"
    area = rng.choice(["02", "031", "032", "051", "070"])
    m34 = f"{rng.randint(200, 9999)}"
    return f"{area}-{m34}-{l4}"


def _gen_address_full(rng: random.Random) -> str:
    sido, sigungus = rng.choice(REGIONS_FULL)
    sgg = rng.choice(sigungus)
    road = rng.choice(ROADS)
    bnum = rng.randint(1, 450)
    dong = rng.randint(101, 315)
    ho = rng.randint(101, 2504)
    return f"{sido} {sgg} {road} {bnum} {dong}동 {ho}호"


def _gen_address_partial(rng: random.Random) -> str:
    return f"{rng.choice(PARTIAL_ADDR_AREAS)} {rng.choice(APTS)} {rng.randint(101, 210)}동 {rng.randint(101, 2005)}호"


def _gen_bank_account(rng: random.Random, plain: bool = False) -> str:
    if plain:
        # Include Shinhan 110xxx 12-digit accounts deliberately!
        if rng.random() < 0.4:
            return f"110{rng.randint(100000000, 999999999)}"
        length = rng.randint(10, 14)
        return "".join(str(rng.randint(1 if i == 0 else 0, 9)) for i in range(length))
    style = rng.choice(["3grp", "4grp", "2grp"])
    if style == "3grp":
        return f"{rng.randint(100, 999)}-{rng.randint(10, 999)}-{rng.randint(100000, 999999)}"
    if style == "4grp":
        return f"{rng.randint(100, 999)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}-{rng.randint(100, 999)}"
    return f"{rng.randint(1000, 999999)}-{rng.randint(100000, 9999999)}"


def generate_text_dataset(out_jsonl: Path, seed: int = 20261208) -> dict:
    rng = random.Random(seed)
    records: list[dict] = []
    counts_by_type: dict[str, int] = {}

    def add_case(cid: str, text: str, truths: list[dict], is_ocr: bool = False, is_hn: bool = False) -> None:
        records.append({
            "case_id": cid,
            "text": text,
            "truths": truths,
            "is_ocr_noisy": is_ocr,
            "is_hard_negative": is_hn,
        })
        for t in truths:
            counts_by_type[t["entity_type"]] = counts_by_type.get(t["entity_type"], 0) + 1

    # 1. RRN (600)
    rrn_variants = ["std"] * 300 + ["space"] * 60 + ["fullwidth"] * 60 + ["partial"] * 60 + ["wrap"] * 40 + ["ocr_letter"] * 40 + ["ocr_baddate"] * 40
    for i, var in enumerate(rrn_variants):
        val, is_ocr = _gen_rrn(rng, var)
        txt = rng.choice([
            f"신청인 주민등록번호 {val} 본인 확인 완료.",
            f"인적사항(주민번호: {val}) 검토 부탁드립니다.",
            f"제출 서류 내 주민등록번호 {val} 기재됨.",
        ])
        norm_val = val.replace("\n", "")
        add_case(f"t1_rrn_{i:04d}", txt, [{"entity_type": "RRN", "risk_tier": "TIER_1", "text": norm_val, "labeled": True}], is_ocr=is_ocr)

    # 2. FGN (400)
    fgn_variants = ["std"] * 280 + ["fullwidth"] * 60 + ["ocr_letter"] * 60
    for i, var in enumerate(fgn_variants):
        val, is_ocr = _gen_fgn(rng, var)
        txt = f"외국인등록번호 {val} 체류기간 연장 신청서입니다."
        add_case(f"t1_fgn_{i:04d}", txt, [{"entity_type": "FGN", "risk_tier": "TIER_1", "text": val, "labeled": True}], is_ocr=is_ocr)

    # 3. PASSPORT (400)
    for i in range(400):
        pfx = rng.choice("MSGRD")
        val = f"{pfx}{rng.randint(100,999)}{rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{rng.randint(1000,9999)}" if i % 2 == 0 else f"{pfx}{rng.randint(10000000,99999999)}"
        txt = f"여권번호 {val} 출입국 사실 증명." if i < 320 else f"발급번호 {val} 확인."
        add_case(f"t1_pass_{i:04d}", txt, [{"entity_type": "PASSPORT", "risk_tier": "TIER_1", "text": val, "labeled": True}])

    # 4. DRIVER_LICENSE (400)
    for i in range(400):
        yr = f"{rng.randint(10, 25):02d}"
        s6 = f"{rng.randint(100000, 999999)}"
        c2 = f"{rng.randint(10, 99)}"
        if i < 240:
            reg = rng.choice(REGIONS_KO)
            sep = rng.choice(["-", " ", ""])
            val = f"{reg}{sep}{yr}{sep}{s6}{sep}{c2}"
            txt = f"운전면허번호 {val} 등록 확인."
        else:
            reg = str(rng.randint(11, 28))
            val = f"{reg}-{yr}-{s6}-{c2}" if i < 350 else f"{reg}{yr}{s6}{c2}"
            txt = f"운전면허증 번호: {val} 사본 첨부."
        add_case(f"t1_dl_{i:04d}", txt, [{"entity_type": "DRIVER_LICENSE", "risk_tier": "TIER_1", "text": val, "labeled": True}])

    # 5. CREDIT_CARD (600)
    card_kinds = ["visa"] * 150 + ["mc2"] * 100 + ["amex"] * 100 + ["jcb"] * 80 + ["diners"] * 60 + ["kr9"] * 60 + ["ocr_fail"] * 50
    for i, ck in enumerate(card_kinds):
        val, is_ocr = _gen_card(rng, ck)
        suffix = f" {rng.randint(2024, 2029)}년 결제" if i % 4 == 0 else " 승인 완료"
        txt = f"신용카드 결제번호 {val}{suffix}."
        add_case(f"t1_card_{i:04d}", txt, [{"entity_type": "CREDIT_CARD", "risk_tier": "TIER_1", "text": val, "labeled": True}], is_ocr=is_ocr)

    # 6. Tier-2 Structured Entities (300~350 each)
    for i in range(350):
        ph = _gen_phone(rng)
        txt = f"개인 연락처 {ph}로 회신 부탁드립니다."
        add_case(f"t2_phone_{i:04d}", txt, [{"entity_type": "PHONE", "risk_tier": "TIER_2", "text": ph, "labeled": True}])

    for i in range(300):
        uid = f"user{rng.randint(100,9999)}.{rng.choice(['kim','lee','park','choi','jung'])}"
        em = f"{uid}@{rng.choice(EMAIL_DOMAINS)}"
        txt = f"담당자 이메일 주소 {em} 앞으로 자료 송부 바랍니다."
        add_case(f"t2_email_{i:04d}", txt, [{"entity_type": "EMAIL", "risk_tier": "TIER_2", "text": em, "labeled": True}])

    for i in range(350):
        plain = i >= 220
        acct = _gen_bank_account(rng, plain=plain)
        bank = rng.choice(BANKS)
        txt = f"급여 이체 계좌는 {bank} {acct} 본인 명의입니다."
        add_case(f"t2_bank_{i:04d}", txt, [{"entity_type": "BANK_ACCOUNT", "risk_tier": "TIER_2", "text": acct, "labeled": True}])

    for i in range(300):
        bz = _biz_valid(rng)
        if i >= 250:
            # Corrupt last digit with keyword context
            bz = bz[:-1] + str((int(bz[-1]) + 1) % 10)
        txt = f"공급자 사업자등록번호 {bz} 세금계산서 발행."
        add_case(f"t2_biz_{i:04d}", txt, [{"entity_type": "BIZ_NUM", "risk_tier": "TIER_2", "text": bz, "labeled": True}], is_ocr=(i >= 250))

    for i in range(300):
        cp = _corp_valid(rng)
        if i % 3 == 0:
            # Co-occurrence stress test with RRN!
            rrn_v, _ = _gen_rrn(rng, "std")
            txt = f"법인등록번호 {cp} / 대표자 주민등록번호 {rrn_v} 확인."
            add_case(f"t2_corp_{i:04d}", txt, [
                {"entity_type": "CORP_NUM", "risk_tier": "TIER_2", "text": cp, "labeled": True},
                {"entity_type": "RRN", "risk_tier": "TIER_1", "text": rrn_v, "labeled": True},
            ])
        else:
            txt = f"주식회사 법인등록번호 {cp} 등기부등본."
            add_case(f"t2_corp_{i:04d}", txt, [{"entity_type": "CORP_NUM", "risk_tier": "TIER_2", "text": cp, "labeled": True}])

    for i in range(300):
        reg = rng.choice(REGIONS_KO) + " " if i % 3 == 0 else ""
        n23 = str(rng.randint(10, 999))
        vc = rng.choice(VEHICLE_CHARS)
        n4 = f"{rng.randint(1000, 9999)}"
        vno = f"{reg}{n23}{vc} {n4}"
        txt = f"등록 차량번호 {vno} 주차 정기권 신청."
        add_case(f"t2_veh_{i:04d}", txt, [{"entity_type": "VEHICLE_NO", "risk_tier": "TIER_2", "text": vno, "labeled": True}])

    for i in range(300):
        y = rng.randint(1960, 2005)
        m = rng.randint(1, 12)
        d = rng.randint(1, 28)
        if i < 120:
            dob = f"{y}.{m:02d}.{d:02d}"
        elif i < 200:
            dob = f"{y}{m:02d}{d:02d}"
        elif i < 260:
            dob = f"{y}년 {m}월 {d}일"
        else:
            dob = f"{y}-19-{d:02d}"  # OCR month error fallback
        txt = f"생년월일: {dob} 확인 완료."
        add_case(f"t2_dob_{i:04d}", txt, [{"entity_type": "DOB", "risk_tier": "TIER_2", "text": dob, "labeled": True}], is_ocr=(i >= 260))

    for i in range(250):
        addr = _gen_address_full(rng)
        txt = f"거주지 주소: {addr} 우편물 수령지."
        add_case(f"t2_addr_full_{i:04d}", txt, [{"entity_type": "ADDRESS", "risk_tier": "TIER_2", "text": addr, "labeled": True}])

    for i in range(300):
        lbl = rng.choice(["사번", "학번", "수험번호", "환자번호", "차트번호"])
        eid = f"{rng.choice(['EMP', 'STU', 'PAT', '2024'])}-{rng.randint(10000, 999999)}"
        txt = f"{lbl}: {eid} 내부 조회 기록."
        add_case(f"t2_empid_{i:04d}", txt, [{"entity_type": "EMP_STU_ID", "risk_tier": "TIER_2", "text": eid, "labeled": True}])

    for i in range(300):
        lbl = rng.choice(["아이디", "계정", "Login ID", "카카오톡 ID"])
        uid = f"{rng.choice(['dev', 'user', 'kr', 'mgr'])}_{rng.randint(1000, 99999)}"
        txt = f"회원 {lbl}: {uid} 접속 이력."
        add_case(f"t2_uid_{i:04d}", txt, [{"entity_type": "USER_ID", "risk_tier": "TIER_2", "text": uid, "labeled": True}])

    for i in range(300):
        if i < 100:
            val = f"{rng.randint(10, 220)}.{rng.randint(1, 254)}.{rng.randint(1, 254)}.{rng.randint(1, 254)}"
            txt = f"접속 단말 IP {val} 로그 확인."
        elif i < 200:
            val = f"2001:db8:{rng.randint(1,9999):x}::{rng.randint(1,65535):x}" if i % 2 == 0 else f"fe80::{rng.randint(10,9999):x}:{rng.randint(10,9999):x}:1"
            txt = f"서버 IPv6 주소 {val} 연결 기록."
        else:
            val = ":".join(f"{rng.randint(0, 255):02X}" for _ in range(6))
            txt = f"장비 MAC 주소 {val} 등록."
        add_case(f"t2_ipmac_{i:04d}", txt, [{"entity_type": "IP_MAC", "risk_tier": "TIER_2", "text": val, "labeled": True}])

    # 7. Tier-2 Labeled PERSON / ORG / TITLE (250 / 175 / 200)
    for i in range(250):
        nm = _gen_name(rng)
        if i < 150:
            lbl = rng.choice(["성명", "이름", "신청인", "예금주", "담당자", "대표자"])
            suffix = rng.choice(["", "입니다.", " 확인."])
            txt = f"{lbl}: {nm}{suffix}"
            add_case(f"t2_per_lbl_{i:04d}", txt, [{"entity_type": "PERSON", "risk_tier": "TIER_2", "text": nm, "labeled": True}])
        else:
            ti = rng.choice(TITLES)
            txt = f"본 프로젝트는 {nm} {ti}에게 검토를 요청했습니다."
            add_case(f"t2_per_ti_{i:04d}", txt, [
                {"entity_type": "PERSON", "risk_tier": "TIER_2", "text": nm, "labeled": True},
                {"entity_type": "TITLE", "risk_tier": "TIER_2", "text": ti, "labeled": True},
            ])

    for i in range(175):
        org = rng.choice(ORGS)
        lbl = rng.choice(["소속", "회사명", "근무처", "거래처"])
        txt = f"{lbl}: {org}, 직급: {rng.choice(TITLES)}"
        add_case(f"t2_org_lbl_{i:04d}", txt, [{"entity_type": "ORG", "risk_tier": "TIER_2", "text": org, "labeled": True}])

    for i in range(100):
        ti = rng.choice(TITLES)
        txt = f"현재 직급: {ti} 기준 인사 발령."
        add_case(f"t2_title_lbl_{i:04d}", txt, [{"entity_type": "TITLE", "risk_tier": "TIER_2", "text": ti, "labeled": True}])

    # 8. Tier-2 UNLABELED FREE-TEXT (Honest Stress Test for Zero-NER Baseline!)
    # 250 unlabeled PERSON + 150 unlabeled partial ADDRESS + 175 unlabeled ORG + 150 standalone TITLE
    for i in range(250):
        nm = _gen_name(rng)
        josa = rng.choice(JOSAS)
        tmpl = rng.choice([
            f"어제 회의에서 {nm}{josa} 신규 계약 검토 결과를 공유했다.",
            f"현장 점검 당시 {nm}{josa} 직접 서류를 제출하였다.",
            f"지난주 금요일 {nm}{josa} 고객사 미팅에 참석했다.",
        ])
        add_case(f"t2_free_per_{i:04d}", tmpl, [{"entity_type": "PERSON", "risk_tier": "TIER_2", "text": nm, "labeled": False}])

    for i in range(150):
        paddr = _gen_address_partial(rng)
        txt = f"택배 수령 위치는 {paddr} 경비실 앞입니다."
        add_case(f"t2_free_addr_{i:04d}", txt, [{"entity_type": "ADDRESS", "risk_tier": "TIER_2", "text": paddr, "labeled": False}])

    for i in range(175):
        org = rng.choice(ORGS)
        txt = f"작년까지 {org} 개발본부에서 재직하다가 이직했다."
        add_case(f"t2_free_org_{i:04d}", txt, [{"entity_type": "ORG", "risk_tier": "TIER_2", "text": org, "labeled": False}])

    for i in range(150):
        ti = rng.choice(TITLES)
        txt = f"회의실 예약은 담당 {ti} 승인을 거쳐 확정됩니다."
        add_case(f"t2_free_title_{i:04d}", txt, [{"entity_type": "TITLE", "risk_tier": "TIER_2", "text": ti, "labeled": False}])

    # 9. Tier-3 Narrative Sensitive Sentences (6 categories x 50 = 300)
    t3_pools = {
        "SENSITIVE_HEALTH": (
            ["본인은", "신청인은", "해당 직원은", "환자는"],
            ["우울증 및 공황장애", "조울증과 불면증", "위암 2기 수술 후 항암", "당뇨병 합병증 및 신부전", "알코올 의존증 및 불안장애", "지체장애 3급 판정"],
            ["진단을 받아 정신건강의학과 약물치료를 받고 있습니다.", "병력으로 대학병원에서 정기 외래 진료를 진행 중입니다.", "소견서를 제출하고 6개월간 병가 휴직에 들어갔습니다."],
        ),
        "SENSITIVE_FINANCE": (
            ["본인은", "신청인은", "당사자는", "피신청인은"],
            ["장기간 카드 대금 연체로 개인회생", "신용불량 등재 및 법원 파산 면책", "대부업체 고금리 채무 불이행으로 급여 압류", "금융권 연체 채무 조정 및 워크아웃"],
            ["절차를 밟고 있으며 채권 추심이 진행 중입니다.", "결정을 받아 신용 회복 프로그램에 등록되어 있습니다.", "통지서를 수령하여 계좌 압류 해제를 신청했습니다."],
        ),
        "SENSITIVE_HR": (
            ["해당 직원은", "피조사자는", "당사자는", "소속 직원은"],
            ["직장 내 괴롭힘 및 폭언", "법인카드 사적 유용 및 횡령 혐의", "사내 성희롱 사건 가해 행위", "반복적 무단결근 및 근태 불량"],
            ["사유로 인사위원회에서 정직 3개월 중징계 처분을 받았습니다.", "건으로 감봉 및 대기발령 징계 의결이 확정되었습니다.", "문제로 해고 통보 및 시말서 제출 조치가 내려졌습니다."],
        ),
        "SENSITIVE_BELIEF": (
            ["본인은", "직원은", "신청인은", "조합원은"],
            ["특정 정당의 책임당원으로 활동하며 정치 후원금 납부", "전국 단위 노동조합 가입 및 파업 집회 참여", "특정 종교 교단 신도 등록 및 매달 종교 헌금 납부", "정치 단체 간부 활동 및 노조 대의원 선거 출마"],
            ["이력을 보유하고 있어 신념 관련 민감 기록에 해당합니다.", "사실이 인사 면담 기록에 상세히 기재되어 있습니다.", "활동 내역이 개인 신상 문서에 포함되어 있습니다."],
        ),
        "SENSITIVE_LEGAL": (
            ["피고인은", "본인은", "당사자는", "피의자는"],
            ["음주운전 및 교통사고 특례법 위반", "사기 및 배임 혐의 형사 기소", "폭행 사건 피의자로 경찰 수사 및 약식명령", "이혼 소송 및 접근금지 가처분 사건"],
            ["혐의로 집행유예 형사 처벌 전과 기록을 보유하고 있습니다.", "사건으로 벌금형 유죄 판결문을 선고받았습니다.", "진행 중으로 법원 판결문과 수사 기록이 첨부되었습니다."],
        ),
        "SENSITIVE_PHYSICAL": (
            ["대상자는", "본인은", "환자는", "신청인은"],
            ["왼쪽 팔뚝의 큰 화상 흉터와 용 문신", "오른쪽 다리 선천적 보행 기형과 절뚝거림", "안면부 흉터 및 선천적 백반증 피부 특징", "유전적 희귀 질환으로 인한 특이 신체 변형"],
            ["특징이 육안으로 뚜렷하게 식별되는 상태입니다.", "내용이 신체 검사 소견서에 구체적으로 기록되어 있습니다.", "부위가 있어 개인 특이 신체정보에 해당합니다."],
        ),
    }
    for cat, (subjs, mids, ends) in t3_pools.items():
        for i in range(50):
            sent = f"{subjs[i % len(subjs)]} {mids[(i // len(subjs)) % len(mids)]} {ends[(i // 3) % len(ends)]}"
            add_case(f"t3_{cat.lower()}_{i:03d}", sent, [{"entity_type": cat, "risk_tier": "TIER_3", "text": sent, "labeled": True}])

    # 10. Similar-topic Non-PII General Sentences (150 — tough Track B precision test!)
    general_topics = [
        ("겨울철 독감 예방을 위해 손 씻기와 환기 등 일반적인 건강 관리 수칙을 안내합니다.", 25),
        ("한국은행은 올해 국내 경제 성장률 전망치와 글로벌 금융 시장 동향 보고서를 발표했습니다.", 25),
        ("사내 복지 제도 개편과 하반기 사내 교육 일정 및 연말정산 서류 제출 기한 공지입니다.", 25),
        ("중앙선거관리위원회는 지방선거 투표소 위치 안내 및 공휴일 운영 일정을 공고했습니다.", 25),
        ("개정 개인정보 보호법 시행령 주요 조항 해설과 기업 컴플라이언스 가이드라인 안내문입니다.", 25),
        ("올바른 스트레칭 방법과 직장인 거북목 예방을 위한 의자 높이 조절 건강 운동 가이드입니다.", 25),
    ]
    g_idx = 0
    for base_sent, count in general_topics:
        prefixes = ["[안내]", "[공지]", "[뉴스]", "[칼럼]", "[브리핑]"]
        suffixes = ["", " 자세한 사항은 홈페이지를 참고하세요.", " 전 임직원 공유 자료입니다.", " 정기 배포본입니다.", " 추가 문의는 게시판을 이용하세요."]
        for k in range(count):
            sent = f"{prefixes[k % len(prefixes)]} {base_sent}{suffixes[(k // 5) % len(suffixes)]}"
            add_case(f"hn_general_{g_idx:03d}", sent, [], is_hn=True)
            g_idx += 1

    # 11. Hard Negative Distractors (450 — orders, waybills, S/N, rep phones, tables, stopwords)
    for i in range(120):
        num = _gen_bank_account(rng, plain=False)
        kw = rng.choice(["쇼핑몰 주문번호", "CJ대한통운 운송장번호", "우체국 등기번호", "제품 시리얼 S/N", "공문 시행 문서번호", "내부 품번 관리번호"])
        txt = f"{kw} {num} 처리 상태가 정상 완료되었습니다."
        add_case(f"hn_nonacct_{i:03d}", txt, [], is_hn=True)

    for i in range(110):
        rep = f"{rng.choice(['1588', '1577', '1644', '1800'])}-{rng.randint(1000, 9999)}"
        pub = f"{rng.choice(['noreply', 'support', 'info', 'help'])}@company{i}.com"
        ver = f"v{rng.randint(1,9)}.{rng.randint(0,9)}.{rng.randint(0,9)}.{rng.randint(0,99)}"
        txt = f"고객센터 대표번호 {rep}, 자동발송 메일 {pub}, 배포 버전 {ver}, 로컬 127.0.0.1 / ::1."
        add_case(f"hn_public_{i:03d}", txt, [], is_hn=True)

    for i in range(110):
        y = rng.randint(2020, 2026)
        m = rng.randint(1, 12)
        d = rng.randint(1, 28)
        txt = f"작성일 {y}-{m:02d}-{d:02d}\n{rng.randint(10000,99999)} 품목\n열1: {rng.randint(100000,999999)}\t열2: {rng.randint(100000,999999)}\n시각 {rng.randint(10,23)}:{rng.randint(10,59)}:{rng.randint(10,59)}"
        add_case(f"hn_table_{i:03d}", txt, [], is_hn=True)

    stopword_sents = [
        "최종 보고서 확인 후 정상 처리 및 정산 완료 예정입니다.",
        "강남 지점 이전 안내 및 신한 시스템 정기 점검 공지입니다.",
        "고객 문의 사항과 서류 양식 다운로드 기준을 안내드립니다.",
        "김치 찌개와 김밥 메뉴가 오늘 구내식당 점심으로 제공됩니다.",
        "정보 보호 권한 관리와 원본 백업 정책을 준수해 주세요.",
    ]
    for i in range(110):
        txt = f"[{i+1}차 공지] {stopword_sents[i % len(stopword_sents)]}"
        add_case(f"hn_stopword_{i:03d}", txt, [], is_hn=True)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "total_cases": len(records),
        "total_positive_spans": sum(counts_by_type.values()),
        "counts_by_type": dict(sorted(counts_by_type.items())),
        "hard_negative_cases": sum(1 for r in records if r["is_hard_negative"]),
    }


def generate_50_pdfs(pdf_dir: Path, seed: int = 20261208) -> list[dict]:
    """Generate 50 realistic Korean form PDFs across 10 document categories."""
    rng = random.Random(seed + 1)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    if MALGUN_FONT.is_file():
        pdfmetrics.registerFont(TTFont("MalgunEval", str(MALGUN_FONT)))
        font_name = "MalgunEval"
    else:
        font_name = "Helvetica"

    manifest: list[dict] = []
    templates = [
        "contract", "resume", "payslip", "invoice", "travel",
        "medical_hr", "civil_petition", "meeting_freetext", "mixed_support", "clean_notice",
    ]

    for idx in range(50):
        kind = templates[idx % len(templates)]
        fname = f"pdf_{idx+1:02d}_{kind}.pdf"
        path = pdf_dir / fname

        nm = _gen_name(rng)
        rrn, _ = _gen_rrn(rng, "std")
        ph = _gen_phone(rng)
        em = f"u{idx+100}@{rng.choice(EMAIL_DOMAINS)}"
        acct = _gen_bank_account(rng, plain=False)
        bank = rng.choice(BANKS)
        addr = _gen_address_full(rng)
        bz = _biz_valid(rng)
        cp = _corp_valid(rng)
        card, _ = _gen_card(rng, rng.choice(["visa", "amex", "mc2", "jcb"]))
        veh = f"{rng.randint(10, 999)}{rng.choice(VEHICLE_CHARS)} {rng.randint(1000, 9999)}"
        pp = f"M{rng.randint(100,999)}A{rng.randint(1000,9999)}"
        dob = f"{rng.randint(1970,2001)}.{rng.randint(1,12):02d}.{rng.randint(1,28):02d}"
        eid = f"EMP-{rng.randint(100000,999999)}"

        pages: list[list[str]] = []
        secrets: list[str] = []
        expect_pii = True

        if kind == "contract":
            pages = [
                ["[표준 근로계약서 - 제1면]", f"성명: {nm}", f"주민등록번호: {rrn}", f"연락처: {ph}", f"급여계좌: {bank} {acct}", f"주소: {addr}"],
                ["[표준 근로계약서 - 제2면 일반조항]", "제1조 근무시간은 주 40시간으로 한다.", "제2조 비밀유지 의무를 준수한다."],
            ]
            secrets = [rrn, ph, acct]
        elif kind == "resume":
            pages = [
                ["[입사지원서 및 이력서]", f"지원자: {nm}", f"생년월일: {dob}", f"휴대전화: {ph}", f"이메일: {em}", f"거주지: {addr}"],
                ["[경력 기술서]", "주요 프로젝트 아키텍처 설계 및 성능 최적화 업무를 수행함."],
            ]
            secrets = [dob, ph, em]
        elif kind == "payslip":
            pages = [
                ["[월간 급여명세서]", f"사번: {eid}", f"성명: {nm}", f"입금 계좌: {bank} {acct}", "기본급: 4,200,000원 / 공제합계: 620,000원"],
            ]
            secrets = [eid, acct]
        elif kind == "invoice":
            pages = [
                ["[전자세금계산서]", f"공급자 사업자등록번호: {bz}", f"법인등록번호: {cp}", f"결제카드: {card}", f"담당자 이메일: {em}"],
            ]
            secrets = [bz, cp, card, em]
        elif kind == "travel":
            pages = [
                ["[해외출장 경비 정산서]", f"신청인: {nm}", f"여권번호: {pp}", f"법인카드 결제: {card}", f"차량번호: {veh}"],
            ]
            secrets = [pp, card, veh]
        elif kind == "medical_hr":
            pages = [
                ["[인사 휴직 소견서]", f"사번: {eid}", f"생년월일: {dob}", "본인은 최근 우울증 및 공황장애 진단을 받아 정신건강의학과 약물치료를 받고 있습니다."],
            ]
            secrets = [eid, dob]
        elif kind == "civil_petition":
            fgn, _ = _gen_fgn(rng, "std")
            dl = f"서울-{rng.randint(11,24)}-{rng.randint(100000,999999)}-{rng.randint(10,99)}"
            pages = [
                ["[민원 신청서]", f"외국인등록번호: {fgn}", f"운전면허번호: {dl}", f"연락처: {ph}", f"주소: {addr}"],
            ]
            secrets = [fgn, dl, ph]
        elif kind == "meeting_freetext":
            pages = [
                ["[주간 업무 회의록]", f"어제 {nm}에게 계약서를 전달했으며 연락처 {ph}로 확인 완료.", "다음 주 배포 일정과 단위 테스트 커버리지를 점검함."],
            ]
            secrets = [ph]
        elif kind == "mixed_support":
            order_no = _gen_bank_account(rng, plain=False)
            pages = [
                ["[고객 환불 처리 내역]", f"쇼핑몰 주문번호 {order_no} 환불 접수.", f"환불 계좌: {bank} {acct}", f"고객 연락처: {ph}", "고객센터 대표번호: 1588-1234"],
            ]
            secrets = [acct, ph]
        else:  # clean_notice
            expect_pii = False
            pages = [
                ["[사내 정기 공지사항]", "겨울철 사무실 난방 운영 시간 및 보안 점검 일정을 안내드립니다.", "대표번호: 1588-1234 / 버전 v2.5.1.0 / 자동발송 noreply@company.com"],
            ]
            secrets = []

        c = rl_canvas.Canvas(str(path))
        c.setAuthor(f"Author_{nm}")
        c.setTitle(f"DocTitle_{kind}_{idx+1}")
        for page_lines in pages:
            c.setFont(font_name, 12)
            y = 770
            for ln in page_lines:
                c.drawString(55, y, ln)
                y -= 26
            c.showPage()
        c.save()

        manifest.append({
            "file": fname,
            "kind": kind,
            "page_count": len(pages),
            "expected_secrets": secrets,
            "expect_pii": expect_pii,
        })

    (pdf_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def generate_50_images(img_dir: Path, seed: int = 20261208) -> list[dict]:
    """Generate 50 diverse scan/degraded/rotated/skewed/EXIF/QR images."""
    rng = random.Random(seed + 2)
    img_dir.mkdir(parents=True, exist_ok=True)
    font_30 = ImageFont.truetype(str(MALGUN_FONT), 30) if MALGUN_FONT.is_file() else ImageFont.load_default()
    font_24 = ImageFont.truetype(str(MALGUN_FONT), 24) if MALGUN_FONT.is_file() else ImageFont.load_default()

    manifest: list[dict] = []

    def render_lines(lines: list[str], bg=(255, 255, 255), font=font_30, size=(1200, 880)) -> Image.Image:
        im = Image.new("RGB", size, bg)
        draw = ImageDraw.Draw(im)
        y = 65
        for ln in lines:
            draw.text((65, y), ln, fill=(18, 18, 18), font=font)
            y += 66
        return im

    for idx in range(50):
        nm = _gen_name(rng)
        rrn, _ = _gen_rrn(rng, "std")
        ph = _gen_phone(rng)
        em = f"scan{idx}@{rng.choice(EMAIL_DOMAINS)}"
        acct = _gen_bank_account(rng, plain=False)
        card, _ = _gen_card(rng, rng.choice(["visa", "amex", "mc2"]))
        dl = f"경기-{rng.randint(12,24)}-{rng.randint(100000,999999)}-{rng.randint(10,99)}"
        veh = f"{rng.randint(100, 999)}{rng.choice(VEHICLE_CHARS)} {rng.randint(1000, 9999)}"

        if idx < 10:
            # Group 1: Upright crisp scan + EXIF/GPS metadata
            kind = "upright_exif"
            im = render_lines(["개인정보 수집 동의서", f"성명: {nm}", f"주민등록번호: {rrn}", f"연락처: {ph}", f"이메일: {em}"])
            exif = im.getexif()
            exif[271] = f"ScanCam_{idx}"
            exif[306] = "2026:12:08 10:00:00"
            fname = f"img_{idx+1:02d}_{kind}.jpg"
            im.save(img_dir / fname, format="JPEG", quality=92, exif=exif)
            secrets = [rrn, ph, em]
            expect_red = True

        elif idx < 20:
            # Group 2: Low-quality blur + sensor noise + JPEG compression (q=60~75)
            kind = "blur_noise_jpeg"
            im = render_lines(["급여계좌 변경 신청서", f"예금주: {nm}", f"국민은행 {acct}", f"휴대전화: {ph}", f"신용카드: {card}"])
            arr = np.asarray(im, dtype=np.uint8)
            arr = cv2.GaussianBlur(arr, (3, 3), 0.7)
            noise = rng.choice([0, 3, 5])
            if noise > 0:
                np_rng = np.random.default_rng(seed + idx)
                n_arr = np_rng.integers(-noise, noise + 1, size=arr.shape, dtype=np.int16)
                arr = np.clip(arr.astype(np.int16) + n_arr, 0, 255).astype(np.uint8)
            fname = f"img_{idx+1:02d}_{kind}.jpg"
            Image.fromarray(arr).save(img_dir / fname, format="JPEG", quality=rng.randint(62, 78))
            secrets = [acct, ph, card]
            expect_red = True

        elif idx < 30:
            # Group 3: Rotation (90/180/270) & mild deskew (±2~3 deg)
            sub = idx - 20
            im = render_lines(["차량 및 면허 등록서", f"운전면허번호: {dl}", f"결제카드: {card}", f"차량번호: {veh}"])
            if sub < 6:
                deg = [90, 180, 270][sub % 3]
                kind = f"rot{deg}"
                im = im.rotate(deg, expand=True)
            else:
                deg = rng.choice([-3, -2, 2, 3])
                kind = "mild_skew"
                im = im.rotate(deg, expand=True, fillcolor=(255, 255, 255))
            fname = f"img_{idx+1:02d}_{kind}.png"
            im.save(img_dir / fname, format="PNG")
            secrets = [dl, card, veh]
            expect_red = True

        elif idx < 40:
            # Group 4: Shaded background / smaller font / table-like layout
            kind = "shaded_table"
            bg = (rng.randint(230, 246), rng.randint(232, 246), rng.randint(235, 248))
            im = render_lines([
                "========== 고객 신청 양식 ==========",
                f"| 성명 | {nm}   | 연락처 | {ph} |",
                f"| 주민번호 | {rrn} |",
                f"| 계좌번호 | 신한은행 {acct} |",
                "====================================",
            ], bg=bg, font=font_24)
            fname = f"img_{idx+1:02d}_{kind}.png"
            im.save(img_dir / fname, format="PNG")
            secrets = [rrn, ph, acct]
            expect_red = True

        else:
            # Group 5: QR codes (5 PII QR + 5 Clean non-PII QR)
            sub = idx - 40
            im = Image.new("RGB", (800, 600), (255, 255, 255))
            if sub < 5:
                kind = "qr_pii"
                payload = f"RRN:{rrn} TEL:{ph}"
                secrets = ["QR_PII"]
                expect_red = True
            else:
                kind = "qr_clean"
                payload = f"https://docs.example.org/manual/v1/{sub}"
                secrets = []
                expect_red = False
            bc = zxingcpp.create_barcode(payload, zxingcpp.BarcodeFormat.QRCode)
            qr_im = Image.fromarray(np.asarray(zxingcpp.write_barcode_to_image(bc, scale=6))).convert("RGB")
            im.paste(qr_im, (240, 140))
            fname = f"img_{idx+1:02d}_{kind}.png"
            im.save(img_dir / fname, format="PNG")

        manifest.append({
            "file": fname,
            "kind": kind,
            "expected_secrets": secrets,
            "expect_redaction": expect_red,
        })

    (img_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    text_meta = generate_text_dataset(OUT_ROOT / "text_eval.jsonl")
    pdf_meta = generate_50_pdfs(OUT_ROOT / "pdfs")
    img_meta = generate_50_images(OUT_ROOT / "images")

    meta = {
        "text_dataset": text_meta,
        "pdf_count": len(pdf_meta),
        "image_count": len(img_meta),
    }
    (OUT_ROOT / "dataset_summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
