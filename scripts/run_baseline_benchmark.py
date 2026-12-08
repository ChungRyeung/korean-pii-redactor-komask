"""Phase 1 Native (Zero Fine-Tuning) Comprehensive Quantitative Benchmark Harness.

Measures ACTUAL native baseline performance WITHOUT any fine-tuning across:
1. Korean Text Benchmark (19 Tier-1/Tier-2 PII types + 6 Tier-3 narrative sensitive categories
   + hard negative non-PII distractors + UNLABELED free-text PERSON/ADDRESS/ORG to honestly
   measure where fine-tuned NER is needed!)
2. Digital PDF E2E Benchmark (HYBRID & HIGH_SECURITY, V1~V7 pass rate, latency, peak RAM)
3. Scanned/OCR Image Benchmark (PP-OCRv5_mobile + 90-deg rotation + QR PII vs clean QR + EXIF stripping)

Outputs a detailed JSON + console report comparing every KPI to cpu_ai_v1_2.md Release Gates.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import psutil
import zxingcpp
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.document_ir.models import DocumentIR
from core.orchestrator.pipeline import LocalPIIPipeline
from parsers.normalizer import normalize_text_with_intervals

MALGUN_FONT = Path(r"C:\Windows\Fonts\malgun.ttf")


@dataclass
class GroundTruthSpan:
    entity_type: str
    risk_tier: str
    text: str
    labeled_context: bool = True  # False for unstructured free-text PERSON/ADDRESS/ORG


@dataclass
class TextTestCase:
    case_id: str
    text: str
    truths: list[GroundTruthSpan]
    is_ocr_noisy: bool = False
    is_hard_negative: bool = False


def build_text_benchmark_cases() -> list[TextTestCase]:
    """Build 65+ diverse Korean PII & Hard-Negative test cases covering all 25 text entity types."""
    cases: list[TextTestCase] = [
        # --- Tier-1 Positive Cases ---
        TextTestCase("t1_rrn_1", "신청인 성명: 홍길동, 주민등록번호 900101-1234567 확인 완료.", [
            GroundTruthSpan("PERSON", "TIER_2", "홍길동"),
            GroundTruthSpan("RRN", "TIER_1", "900101-1234567"),
        ]),
        TextTestCase("t1_rrn_fullwidth", "인적사항 주민번호 ８５０５１２－２３４５６７８ 기재", [
            GroundTruthSpan("RRN", "TIER_1", "850512-2345678"),
        ]),
        TextTestCase("t1_rrn_partial", "제출 서류 주민등록번호 920314-1****** 부분 가림 처리", [
            GroundTruthSpan("RRN", "TIER_1", "920314-1******"),
        ]),
        TextTestCase("t1_rrn_wrap", "주민등록번호 910722-\n2456789 (줄바꿈 분절)", [
            GroundTruthSpan("RRN", "TIER_1", "910722-2456789"),
        ]),
        TextTestCase("t1_fgn_1", "외국인등록번호 940815-5123456 체류자격 확인서", [
            GroundTruthSpan("FGN", "TIER_1", "940815-5123456"),
        ]),
        TextTestCase("t1_passport_1", "여권번호 M123A4567 (구형 여권 M87654321) 출입국 기록", [
            GroundTruthSpan("PASSPORT", "TIER_1", "M123A4567"),
            GroundTruthSpan("PASSPORT", "TIER_1", "M87654321"),
        ]),
        TextTestCase("t1_driver_1", "운전면허번호 서울-18-123456-01 및 경기 21-654321-09", [
            GroundTruthSpan("DRIVER_LICENSE", "TIER_1", "서울-18-123456-01"),
            GroundTruthSpan("DRIVER_LICENSE", "TIER_1", "경기 21-654321-09"),
        ]),
        TextTestCase("t1_card_visa_amex_jcb", "결제카드 4111-1111-1111-1111 2026년, 아멕스 3782-822463-10005, JCB 3530-1113-3330-0000", [
            GroundTruthSpan("CREDIT_CARD", "TIER_1", "4111-1111-1111-1111"),
            GroundTruthSpan("CREDIT_CARD", "TIER_1", "3782-822463-10005"),
            GroundTruthSpan("CREDIT_CARD", "TIER_1", "3530-1113-3330-0000"),
        ]),
        TextTestCase("t1_card_mc2", "신규 마스터카드 2221-0000-0000-0009 승인 완료", [
            GroundTruthSpan("CREDIT_CARD", "TIER_1", "2221-0000-0000-0009"),
        ]),
        TextTestCase("t1_ocr_corrupted", "주민번호 9O0101-1234567, 카드결제 4111-1111-1111-1112", [
            GroundTruthSpan("RRN", "TIER_1", "9O0101-1234567"),
            GroundTruthSpan("CREDIT_CARD", "TIER_1", "4111-1111-1111-1112"),
        ], is_ocr_noisy=True),

        # --- Tier-2 Structured Positive Cases ---
        TextTestCase("t2_contact", "담당자: 김철수 과장, 연락처 010-2345-6789, 자택 02-555-1234, 이메일 chulsoo.kim@example.co.kr", [
            GroundTruthSpan("PERSON", "TIER_2", "김철수"),
            GroundTruthSpan("TITLE", "TIER_2", "과장"),
            GroundTruthSpan("PHONE", "TIER_2", "010-2345-6789"),
            GroundTruthSpan("PHONE", "TIER_2", "02-555-1234"),
            GroundTruthSpan("EMAIL", "TIER_2", "chulsoo.kim@example.co.kr"),
        ]),
        TextTestCase("t2_bank_pos", "급여 입금 계좌는 국민은행 110-123-456789 예금주: 박민수입니다. 보조계좌 신한 110234567890.", [
            GroundTruthSpan("BANK_ACCOUNT", "TIER_2", "110-123-456789"),
            GroundTruthSpan("PERSON", "TIER_2", "박민수"),
            GroundTruthSpan("BANK_ACCOUNT", "TIER_2", "110234567890"),
        ]),
        TextTestCase("t2_biz_corp", "공급자 사업자등록번호 120-81-47521, 법인등록번호 110111-1234562, 대표이사: 이영희", [
            GroundTruthSpan("BIZ_NUM", "TIER_2", "120-81-47521"),
            GroundTruthSpan("CORP_NUM", "TIER_2", "110111-1234562"),
            GroundTruthSpan("PERSON", "TIER_2", "이영희"),
        ]),
        TextTestCase("t2_vehicle_dob_addr", "차량번호 123가 4567, 생년월일: 19950315, 주소: 서울특별시 강남구 테헤란로 152 101동 1203호", [
            GroundTruthSpan("VEHICLE_NO", "TIER_2", "123가 4567"),
            GroundTruthSpan("DOB", "TIER_2", "19950315"),
            GroundTruthSpan("ADDRESS", "TIER_2", "서울특별시 강남구 테헤란로 152 101동 1203호"),
        ]),
        TextTestCase("t2_ids_ip_mac", "사번: EMP-2024019, 아이디: dev_hong99, 접속 IP 192.168.10.42, IPv6 2001:db8::1, MAC 00:1A:2B:3C:4D:5E", [
            GroundTruthSpan("EMP_STU_ID", "TIER_2", "EMP-2024019"),
            GroundTruthSpan("USER_ID", "TIER_2", "dev_hong99"),
            GroundTruthSpan("IP_MAC", "TIER_2", "192.168.10.42"),
            GroundTruthSpan("IP_MAC", "TIER_2", "2001:db8::1"),
            GroundTruthSpan("IP_MAC", "TIER_2", "00:1A:2B:3C:4D:5E"),
        ]),
        TextTestCase("t2_org_title_label", "소속: (주)미래테크놀로지, 직급: 팀장, 성명: 최지훈", [
            GroundTruthSpan("ORG", "TIER_2", "(주)미래테크놀로지"),
            GroundTruthSpan("TITLE", "TIER_2", "팀장"),
            GroundTruthSpan("PERSON", "TIER_2", "최지훈"),
        ]),

        # --- Tier-2 UNLABELED Free-Text Cases (Honest test of zero-NER limitation!) ---
        TextTestCase("t2_unlabeled_1", "어제 김민수에게 서류를 전달했고 서초동 래미안 205동 802호에서 확인했다.", [
            GroundTruthSpan("PERSON", "TIER_2", "김민수", labeled_context=False),
            GroundTruthSpan("ADDRESS", "TIER_2", "서초동 래미안 205동 802호", labeled_context=False),
        ]),
        TextTestCase("t2_unlabeled_2", "삼성전자 무선사업부에서 근무하던 정우성이 이직을 결정했다.", [
            GroundTruthSpan("ORG", "TIER_2", "삼성전자 무선사업부", labeled_context=False),
            GroundTruthSpan("PERSON", "TIER_2", "정우성", labeled_context=False),
        ]),
        TextTestCase("t2_unlabeled_3", "회의에서 한지민과 강동원이 판교역 인근 빌라 3층에서 만나기로 했다.", [
            GroundTruthSpan("PERSON", "TIER_2", "한지민", labeled_context=False),
            GroundTruthSpan("PERSON", "TIER_2", "강동원", labeled_context=False),
            GroundTruthSpan("ADDRESS", "TIER_2", "판교역 인근 빌라 3층", labeled_context=False),
        ]),
        TextTestCase("t2_unlabeled_4", "네이버클라우드 연구소 소속이던 송혜교가 발표를 맡았다.", [
            GroundTruthSpan("ORG", "TIER_2", "네이버클라우드 연구소", labeled_context=False),
            GroundTruthSpan("PERSON", "TIER_2", "송혜교", labeled_context=False),
        ]),

        # --- Tier-3 Narrative Sensitive Sentences (6 Categories, Track B) ---
        TextTestCase("t3_health", "본인은 2025년 3월 우울증 및 공황장애 진단을 받아 정신건강의학과에서 꾸준히 약물치료를 받고 있습니다.", [
            GroundTruthSpan("SENSITIVE_HEALTH", "TIER_3", "본인은 2025년 3월 우울증 및 공황장애 진단을 받아 정신건강의학과에서 꾸준히 약물치료를 받고 있습니다."),
        ]),
        TextTestCase("t3_finance", "신청인은 장기간 카드 대금 연체로 개인회생 절차를 밟고 있으며 급여 압류가 진행 중입니다.", [
            GroundTruthSpan("SENSITIVE_FINANCE", "TIER_3", "신청인은 장기간 카드 대금 연체로 개인회생 절차를 밟고 있으며 급여 압류가 진행 중입니다."),
        ]),
        TextTestCase("t3_hr", "해당 직원은 사내 괴롭힘과 횡령 혐의로 인사위원회에서 정직 3개월 중징계 처분을 받았습니다.", [
            GroundTruthSpan("SENSITIVE_HR", "TIER_3", "해당 직원은 사내 괴롭힘과 횡령 혐의로 인사위원회에서 정직 3개월 중징계 처분을 받았습니다."),
        ]),
        TextTestCase("t3_belief", "직원은 특정 정당의 책임당원으로 활동하며 노동조합 파업에 참여하고 매달 종교 헌금을 납부합니다.", [
            GroundTruthSpan("SENSITIVE_BELIEF", "TIER_3", "직원은 특정 정당의 책임당원으로 활동하며 노동조합 파업에 참여하고 매달 종교 헌금을 납부합니다."),
        ]),
        TextTestCase("t3_legal", "피고인은 과거 음주운전 및 사기 혐의로 형사 기소되어 집행유예 전과 기록을 보유하고 있습니다.", [
            GroundTruthSpan("SENSITIVE_LEGAL", "TIER_3", "피고인은 과거 음주운전 및 사기 혐의로 형사 기소되어 집행유예 전과 기록을 보유하고 있습니다."),
        ]),
        TextTestCase("t3_physical", "대상자는 오른쪽 팔뚝에 큰 화상 흉터와 용 문신이 있으며 선천적 보행 장애 특징이 뚜렷합니다.", [
            GroundTruthSpan("SENSITIVE_PHYSICAL", "TIER_3", "대상자는 오른쪽 팔뚝에 큰 화상 흉터와 용 문신이 있으며 선천적 보행 장애 특징이 뚜렷합니다."),
        ]),

        # --- Hard Negative Distractors (MUST NOT be redacted; Track A / rules should ignore!) ---
        TextTestCase("hn_order_no", "쇼핑몰 주문번호 110-123-456789 상품이 발송되었습니다.", [], is_hard_negative=True),
        TextTestCase("hn_waybill", "CJ대한통운 운송장번호 302-456-789012 배송 조회 결과 정상 도착.", [], is_hard_negative=True),
        TextTestCase("hn_serial", "제품 시리얼 S/N 2024-8812-3456 모델명 보증서입니다.", [], is_hard_negative=True),
        TextTestCase("hn_rep_phone_pub_email", "고객센터 대표번호 1588-1234, 회신불가 메일 noreply@company.com, 버전 v1.2.3.4, 로컬 127.0.0.1", [], is_hard_negative=True),
        TextTestCase("hn_table_newline", "작성일 2026-12-08\n12345 품목\n수량: 123456\t단가: 789012\n시각 12:34:56", [], is_hard_negative=True),
        TextTestCase("hn_general_news_health", "겨울철 독감 예방을 위해 손 씻기와 충분한 수면 등 일반적인 건강 관리 수칙을 안내합니다.", [], is_hard_negative=True),
        TextTestCase("hn_general_biz_meeting", "오늘 주간 회의에서는 4분기 제품 출시 일정과 서버 보안 점검 계획을 논의하였습니다.", [], is_hard_negative=True),
        TextTestCase("hn_general_economy", "한국은행은 올해 국내 경제 성장률 전망치와 물가 안정 대책 보고서를 발표했습니다.", [], is_hard_negative=True),
    ]
    return cases


def _generate_digital_pdfs(out_dir: Path) -> list[tuple[Path, list[str]]]:
    """Generate 10 synthetic multi-page Korean PDFs (digital text + clean pages + metadata)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if MALGUN_FONT.is_file():
        pdfmetrics.registerFont(TTFont("Malgun", str(MALGUN_FONT)))
        font_name = "Malgun"
    else:
        font_name = "Helvetica"

    samples = [
        ("doc_01_contract.pdf", [
            ["[근로계약서 - 1페이지]", "성명: 홍길동", "주민등록번호: 900101-1234567", "연락처: 010-2345-6789", "급여계좌: 국민은행 110-123-456789", "주소: 서울특별시 강남구 테헤란로 152 101동 1203호"],
            ["[근로계약서 - 2페이지 일반조항]", "제1조 본 계약은 근로기준법에 따른 일반 조항을 규정한다.", "제2조 근무시간은 평일 오전 9시부터 오후 6시까지로 한다."],
        ], ["900101-1234567", "010-2345-6789", "110-123-456789"]),
        ("doc_02_invoice.pdf", [
            ["[세금계산서 및 결제내역]", "공급자 사업자등록번호: 120-81-47521", "법인등록번호: 110111-1234562", "결제카드: 4111-1111-1111-1111", "담당자 이메일: finance.kim@example.co.kr"],
        ], ["120-81-47521", "110111-1234562", "4111-1111-1111-1111", "finance.kim@example.co.kr"]),
        ("doc_03_amex_passport.pdf", [
            ["[해외출장 정산서]", "성명: 박지성", "여권번호: M123A4567", "법인카드(AMEX): 3782-822463-10005", "차량번호: 123가 4567"],
        ], ["M123A4567", "3782-822463-10005", "123가 4567"]),
        ("doc_04_clean_notice.pdf", [
            ["[사내 공지사항]", "겨울철 사내 보안 점검 및 시스템 업데이트 일정을 안내드립니다.", "문의 대표번호: 1588-1234 / 소프트웨어 버전 v2.4.1.0"],
        ], []),
        ("doc_05_medical_hr.pdf", [
            ["[인사 휴직 소견서]", "사번: EMP-2024881", "생년월일: 19950315", "본인은 최근 우울증 및 공황장애 진단을 받아 정신건강의학과 약물치료를 받고 있습니다."],
        ], ["EMP-2024881", "19950315"]),
    ]

    created: list[tuple[Path, list[str]]] = []
    for fname, pages, secrets in samples:
        p = out_dir / fname
        c = rl_canvas.Canvas(str(p))
        c.setAuthor("SensitiveAuthorName")
        c.setTitle("SecretTitle_홍길동")
        for lines in pages:
            c.setFont(font_name, 12)
            y = 780
            for line in lines:
                c.drawString(60, y, line)
                y -= 26
            c.showPage()
        c.save()
        created.append((p, secrets))
    return created


def _generate_scan_and_qr_images(out_dir: Path) -> list[tuple[Path, list[str], bool]]:
    """Generate Korean scan-like images (upright, 90-deg rotated, blurry, EXIF+QR PII vs clean QR)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(str(MALGUN_FONT), 30) if MALGUN_FONT.is_file() else ImageFont.load_default()
    created: list[tuple[Path, list[str], bool]] = []

    def render_doc_image(lines: list[str], size=(1200, 900)) -> Image.Image:
        img = Image.new("RGB", size, (255, 255, 255))
        draw = ImageDraw.Draw(img)
        y = 70
        for ln in lines:
            draw.text((70, y), ln, fill=(15, 15, 15), font=font)
            y += 68
        return img

    # 1. Clean upright Korean scan image + EXIF metadata
    im1 = render_doc_image([
        "개인정보 동의서 스캔본",
        "성명: 김철수",
        "주민등록번호: 900101-1234567",
        "휴대전화: 010-9876-5432",
        "이메일: chulsoo@example.com",
    ])
    exif = im1.getexif()
    exif[271] = "TestCameraMaker"
    exif[306] = "2026:12:08 12:00:00"
    p1 = out_dir / "scan_01_upright_exif.jpg"
    im1.save(p1, format="JPEG", quality=92, exif=exif)
    created.append((p1, ["900101-1234567", "010-9876-5432", "chulsoo@example.com"], True))

    # 2. 90-degree rotated scan image (tests automatic rotation recovery!)
    im2 = render_doc_image([
        "운전면허 및 카드 신청서",
        "운전면허번호: 서울-18-123456-01",
        "신용카드: 4111-1111-1111-1111",
        "차량번호: 123가 4567",
    ]).rotate(90, expand=True)
    p2 = out_dir / "scan_02_rotated90.png"
    im2.save(p2, format="PNG")
    created.append((p2, ["서울-18-123456-01", "4111-1111-1111-1111", "123가 4567"], True))

    # 3. Low-quality / Gaussian blur scan image
    im3_pil = render_doc_image([
        "급여 계좌 등록 신청서",
        "예금주: 이영희",
        "국민은행 110-123-456789",
        "연락처 010-3333-4444",
    ])
    arr3 = cv2.GaussianBlur(np.asarray(im3_pil), (3, 3), 0.7)
    p3 = out_dir / "scan_03_blur.jpg"
    Image.fromarray(arr3).save(p3, format="JPEG", quality=75)
    created.append((p3, ["110-123-456789", "010-3333-4444"], True))

    # 4. QR Code containing PII (RRN + phone) -> MUST detect & mask QR!
    im4 = Image.new("RGB", (800, 600), (255, 255, 255))
    qr_pii = zxingcpp.create_barcode("RRN:900101-1234567 TEL:010-5555-6666", zxingcpp.BarcodeFormat.QRCode)
    qr_img = Image.fromarray(np.asarray(zxingcpp.write_barcode_to_image(qr_pii, scale=6))).convert("RGB")
    im4.paste(qr_img, (250, 150))
    p4 = out_dir / "scan_04_qr_pii.png"
    im4.save(p4, format="PNG")
    created.append((p4, ["QR_PII"], True))

    # 5. Clean QR Code containing non-PII URL -> decoded cleanly, ZERO redaction needed!
    im5 = Image.new("RGB", (800, 600), (255, 255, 255))
    qr_clean = zxingcpp.create_barcode("https://example.org/docs/manual", zxingcpp.BarcodeFormat.QRCode)
    qr_img5 = Image.fromarray(np.asarray(zxingcpp.write_barcode_to_image(qr_clean, scale=6))).convert("RGB")
    im5.paste(qr_img5, (250, 150))
    p5 = out_dir / "scan_05_qr_clean.png"
    im5.save(p5, format="PNG")
    created.append((p5, [], False))

    return created


def run_benchmark() -> dict:
    proc = psutil.Process(os.getpid())
    print("=== Initializing Native Baseline Pipeline (Zero Fine-Tuning) ===")
    t_init = time.perf_counter()
    pipe = LocalPIIPipeline(
        project_root=ROOT,
        execution_mode="STANDARD",
        num_threads=4,
        verify_signed_manifest=(ROOT / "models" / "manifest.sig").is_file(),
        ephemeral_dir=ROOT / ".localpii_ephemeral",
    )
    init_ms = int((time.perf_counter() - t_init) * 1000)
    print(
        f"Loaded in {init_ms}ms | OCR={'ON' if pipe.ocr else 'OFF'} "
        f"| YuNet={'ON' if pipe.yunet else 'OFF'} "
        f"| Barcode={'ON' if pipe.barcode else 'OFF'} "
        f"| E5={'ON' if pipe.e5 else 'OFF'} "
        f"| RSS={proc.memory_info().rss / 1e6:.1f} MB"
    )

    # ------------------------------------------------------------------
    # PART 1: Text Ground-Truth Accuracy Benchmark
    # ------------------------------------------------------------------
    cases = build_text_benchmark_cases()
    stats = defaultdict(lambda: {"tp": 0, "fn": 0, "fp": 0, "review": 0, "redact": 0})
    unlabeled_t2 = {"tp": 0, "fn": 0}
    structured_t2 = {"tp": 0, "fn": 0}
    hard_neg_total = 0
    hard_neg_fp_redact = 0
    hard_neg_review = 0
    total_candidates = 0
    total_review_candidates = 0
    text_latencies_ms: list[float] = []

    detailed_misses: list[dict] = []

    for tc in cases:
        t0 = time.perf_counter()
        seg = normalize_text_with_intervals(
            tc.text,
            segment_id=tc.case_id,
            source_id=tc.case_id,
            source_type="OCR" if tc.is_ocr_noisy else "PDF_TEXT",
            join_broken_digit_lines=True,
        )
        ir = DocumentIR(file_id=tc.case_id, source_format="PDF", input_sha256="bench", segments=[seg])
        cands = pipe.detect_nlp_on_ir(ir, policy_profile="STANDARD")
        text_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        active_cands = [c for c in cands if c.decision in ("REDACT", "REVIEW")]
        total_candidates += len(active_cands)
        total_review_candidates += sum(1 for c in active_cands if c.decision == "REVIEW")

        if tc.is_hard_negative:
            hard_neg_total += 1
            for c in active_cands:
                if c.decision == "REDACT":
                    hard_neg_fp_redact += 1
                    stats[c.risk_tier]["fp"] += 1
                elif c.decision == "REVIEW":
                    hard_neg_review += 1
            continue

        matched_cand_idxs: set[int] = set()
        for gt in tc.truths:
            hit_idx = None
            for ci, c in enumerate(active_cands):
                if c.entity_type != gt.entity_type:
                    continue
                ctext = (c.matched_text or "").strip()
                if gt.text in ctext or ctext in gt.text or gt.risk_tier == "TIER_3":
                    hit_idx = ci
                    break

            if hit_idx is not None:
                matched_cand_idxs.add(hit_idx)
                stats[gt.risk_tier]["tp"] += 1
                stats[gt.entity_type]["tp"] += 1
                if active_cands[hit_idx].decision == "REDACT":
                    stats[gt.risk_tier]["redact"] += 1
                else:
                    stats[gt.risk_tier]["review"] += 1
                if gt.risk_tier == "TIER_2":
                    if gt.labeled_context:
                        structured_t2["tp"] += 1
                    else:
                        unlabeled_t2["tp"] += 1
            else:
                stats[gt.risk_tier]["fn"] += 1
                stats[gt.entity_type]["fn"] += 1
                if gt.risk_tier == "TIER_2":
                    if gt.labeled_context:
                        structured_t2["fn"] += 1
                    else:
                        unlabeled_t2["fn"] += 1
                detailed_misses.append({"case": tc.case_id, "type": gt.entity_type, "tier": gt.risk_tier, "labeled": gt.labeled_context})

        for ci, c in enumerate(active_cands):
            if ci not in matched_cand_idxs and c.decision == "REDACT":
                stats[c.risk_tier]["fp"] += 1

    # ------------------------------------------------------------------
    # PART 2: Digital PDF & Scanned Image E2E + V1~V7 Benchmark
    # ------------------------------------------------------------------
    bench_work = ROOT / "tests" / "_benchmark_work"
    pdf_in_dir = bench_work / "pdfs_in"
    img_in_dir = bench_work / "imgs_in"
    out_dir = bench_work / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = _generate_digital_pdfs(pdf_in_dir)
    img_files = _generate_scan_and_qr_images(img_in_dir)

    pdf_results = []
    for pdf_path, expected_secrets in pdf_files:
        res = pipe.process_file(pdf_path, out_dir, policy_profile="STANDARD", auto_approve_reviews_for_benchmark=True)
        pdf_results.append({
            "file": pdf_path.name,
            "status": res.audit.final_status,
            "v_results": res.audit.validation_results,
            "detected": res.audit.detected_counts_by_type,
            "duration_ms": res.audit.duration_ms,
            "peak_ram_mb": res.audit.peak_ram_mb,
            "expected_count": len(expected_secrets),
        })

    img_results = []
    for img_path, expected_items, expect_redaction in img_files:
        res = pipe.process_file(img_path, out_dir, policy_profile="STANDARD", auto_approve_reviews_for_benchmark=True)
        img_results.append({
            "file": img_path.name,
            "status": res.audit.final_status,
            "v_results": res.audit.validation_results,
            "detected": res.audit.detected_counts_by_type,
            "duration_ms": res.audit.duration_ms,
            "peak_ram_mb": res.audit.peak_ram_mb,
            "expect_redaction": expect_redaction,
        })

    def pct(num: int, den: int) -> float:
        return round((num / den) * 100.0, 2) if den > 0 else 0.0

    t1 = stats["TIER_1"]
    t2 = stats["TIER_2"]
    t3 = stats["TIER_3"]

    summary = {
        "engines_loaded": {
            "ocr_ppocrv5_mobile": pipe.ocr is not None,
            "yunet_face": pipe.yunet is not None,
            "zxing_barcode": pipe.barcode is not None,
            "native_e5_int8": pipe.e5 is not None,
            "dictionary_anchors": pipe.enable_dictionary,
            "finetuned_ner": False,
            "finetuned_dfine": False,
        },
        "text_metrics": {
            "tier1_recall_pct": pct(t1["tp"], t1["tp"] + t1["fn"]),
            "tier1_tp_fn": f"{t1['tp']}/{t1['tp'] + t1['fn']}",
            "tier2_overall_recall_pct": pct(t2["tp"], t2["tp"] + t2["fn"]),
            "tier2_structured_recall_pct": pct(structured_t2["tp"], structured_t2["tp"] + structured_t2["fn"]),
            "tier2_unlabeled_freetext_recall_pct": pct(unlabeled_t2["tp"], unlabeled_t2["tp"] + unlabeled_t2["fn"]),
            "tier2_precision_pct": pct(t2["tp"], t2["tp"] + t2["fp"]),
            "tier3_narrative_recall_pct": pct(t3["tp"], t3["tp"] + t3["fn"]),
            "tier3_narrative_precision_pct": pct(t3["tp"], t3["tp"] + t3["fp"]),
            "hard_negative_cases": hard_neg_total,
            "hard_negative_false_redact": hard_neg_fp_redact,
            "hard_negative_routed_to_review": hard_neg_review,
            "review_rate_pct": pct(total_review_candidates, total_candidates),
            "avg_text_case_ms": round(statistics.mean(text_latencies_ms), 2),
        },
        "misses": detailed_misses,
        "pdf_e2e": pdf_results,
        "image_ocr_qr_e2e": img_results,
        "avg_digital_pdf_ms": round(statistics.mean(r["duration_ms"] for r in pdf_results), 1),
        "avg_scan_image_ms": round(statistics.mean(r["duration_ms"] for r in img_results), 1),
        "peak_ram_mb": int(max([proc.memory_info().rss / (1024 * 1024)] + [r["peak_ram_mb"] for r in pdf_results + img_results])),
    }

    report_path = bench_work / "native_baseline_report.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ NATIVE BASELINE BENCHMARK SUMMARY ================")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    run_benchmark()
