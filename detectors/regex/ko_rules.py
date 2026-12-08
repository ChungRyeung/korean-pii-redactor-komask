"""LocalPII v1.2 Rev.2 Korean Rule-Based PII Detector.

Implements all P0 fixes:
- Accepts pre-normalized text from central normalizer (NO internal NFKC).
- Horizontal separators only ([ -] / [-. ]) to prevent table/newline false positives.
- Credit cards: Visa, MC (51-55, 2221-2720), Amex (4-6-5), JCB, Diners, Discover, UnionPay, KR 9xxx
  with trailing-space prefix Luhn extraction.
- IPv6: RFC 4291 validation via stdlib ipaddress.IPv6Address (zero ReDoS, handles :: compression).
- CORP_NUM nearest preceding 15-char '법인' label priority over RRN.
- DOB: separated + compact 8-digit + OCR month/day fallback.
- Checksums are confidence boosters / REVIEW routers only (never silent drop on OCR/keyword).
"""

from __future__ import annotations

import calendar
import ipaddress
import re
from dataclasses import dataclass

from parsers.normalizer import make_ocr_digit_repaired_copy


@dataclass
class RegexMatch:
    entity_type: str
    risk_tier: str
    start: int
    end: int
    confidence: float
    detectors: list[str]
    is_ocr_fallback_only: bool = False
    hard_positive: bool = False
    has_conflicting_keywords: bool = False
    eligible_for_ignore: bool = False


BANK_KEYWORDS = re.compile(
    r"(계좌|입금|출금|예금주|송금|이체|환불|국민|신한|우리|하나|농협|기업|카카오뱅크|토스뱅크|케이뱅크|새마을|우체국|수협|신협|부산은행|대구은행|광주은행|전북은행|경남은행|제주은행|SC제일|씨티)"
)
NON_ACCOUNT_KEYWORDS = re.compile(
    r"(주문번호|송장|운송장|등기번호|시리얼|S/N|모델명|품번|제품번호|바코드|문서번호|시행|관리번호|접수번호|버전|ver\.?)",
    re.IGNORECASE,
)
CARD_KEYWORDS = re.compile(
    r"(카드|신용카드|체크카드|결제|승인|VISA|MASTER|AMEX|JCB|DINERS|BC|국민카드|신한카드|삼성카드|현대카드|롯데카드)",
    re.IGNORECASE,
)
BIZ_KEYWORDS = re.compile(r"(사업자|사업자번호|사업자등록번호|공급자)")
CORP_KEYWORDS = re.compile(r"(법인등록번호|법인번호|법인)")
RRN_KEYWORDS = re.compile(r"(주민|주민번호|주민등록번호|외국인등록번호|신분증)")
PASSPORT_KEYWORDS = re.compile(r"(여권|passport)", re.IGNORECASE)
DRIVER_KEYWORDS = re.compile(r"(운전면허|면허번호|면허증|driver|license)", re.IGNORECASE)

PUBLIC_EMAIL_PREFIXES = ("noreply@", "no-reply@", "support@", "info@", "help@", "admin@", "contact@", "webmaster@")
REP_PHONE_PREFIXES = ("1588", "1577", "1544", "1566", "1599", "1644", "1661", "1666", "1688", "1800", "1899")

# Precompiled patterns (strictly horizontal separators only — NO \s)
_ID13_PAT = re.compile(r"(?<![0-9])(\d{2})(\d{2})(\d{2})[-. ]?(\d{7})(?![0-9])")
_RRN_PARTIAL_PAT = re.compile(r"(?<![0-9])(\d{2})(\d{2})(\d{2})[-. ]?([1-8][*\dxX●]{6})(?![0-9])")
_PASSPORT_PAT = re.compile(r"(?<![A-Za-z0-9])([MSGRDmsgrd]\d{3}[A-Za-z]\d{4}|[MSGRDmsgrd]\d{8})(?![A-Za-z0-9])")
_DRIVER_PAT = re.compile(
    r"(?<![가-힣0-9])((?:서울|부산|대구|인천|광주|대전|울산|경기|강원|충북|충남|전북|전남|경북|경남|제주|1[1-9]|2[0-8])[- ]?\d{2}[- ]?\d{6}[- ]?\d{2})(?![0-9])"
)
_CARD_PAT = re.compile(
    r"(?<![0-9])((?:4\d{3}|5[1-5]\d{2}|2(?:22[1-9]|2[3-9]\d|[3-6]\d{2}|7[01]\d|720)|3[47]\d{2}|35(?:2[89]|[3-8]\d)|3(?:0[0-5]|[689]\d)\d|6011|65\d{2}|62\d{2}|9\d{3})(?:[ -]?\d){9,15})(?![0-9])"
)
_PHONE_PAT = re.compile(
    r"(?<![0-9])((?:\+?82[- ]?)?0?(?:1[016789]|2|3[1-3]|4[1-4]|5[1-5]|6[1-4]|70)[-. )]? ?\d{3,4}[-. ]?\d{4})(?![0-9])"
)
_EMAIL_PAT = re.compile(
    r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]+\.[A-Za-z]{2,15})(?![A-Za-z0-9._%+-])"
)
_BIZ_PAT = re.compile(r"(?<![0-9])(\d{3}[- ]?\d{2}[- ]?\d{5})(?![0-9])")
_ACCT_SEP_PAT = re.compile(r"(?<![0-9])(\d{2,6}[- ]\d{2,8}(?:[- ]\d{1,7}){0,2})(?![0-9])")
_ACCT_PLAIN_PAT = re.compile(r"(?<![0-9])(\d{10,16})(?![0-9])")
_VEHICLE_PAT = re.compile(
    r"(?<![0-9가-힣])((?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)? ?\d{2,3} ?[가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주아바사자하허호배] ?\d{4})(?![0-9])"
)
_DOB_STD_PAT = re.compile(
    r"(?:생년월일|출생일|생일)[ ]*[:：]?[ ]*((?:19|20)\d{2}(?:[.\-/년 ]+(?:0?[1-9]|1[0-2])[.\-/월 ]+(?:0?[1-9]|[12]\d|3[01])일?|(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])))(?![0-9])"
)
_DOB_FALLBACK_PAT = re.compile(
    r"(?:생년월일|출생일|생일)[ ]*[:：]?[ ]*((?:19|20)\d{2}(?:[.\-/년 ]+\d{1,2}[.\-/월 ]+\d{1,2}일?|\d{4}))(?![0-9])"
)
_ADDRESS_PAT = re.compile(
    r"(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)(?:특별시|광역시|특별자치시|특별자치도|도)?[ ]+[가-힣]{1,6}(?:시|군|구)[ ]+[가-힣0-9· ]{1,25}?(?:로|길|동|읍|면)[ ]+\d+(?:-\d+)?(?:[ ]*[,(]?[ ]*(?:\d+동[ ]*\d+호|\d+층|지하 ?\d+층|[가-힣A-Za-z0-9]+(?:아파트|빌라|오피스텔|타워)[ ]*\d*동?[ ]*\d*호?))?"
)
_EMP_STU_PAT = re.compile(
    r"(?:사번|사원번호|학번|수험번호|군번|환자번호|차트번호)[ ]*[:：#]?[ ]*([A-Za-z0-9-]{5,15})"
)
_USER_ID_PAT = re.compile(
    r"(?:아이디|계정|ID|Login[ ]*ID|SNS|인스타|카카오톡[ ]*ID)[ ]*[:：]?[ ]*(@?[A-Za-z0-9._-]{4,30})",
    re.IGNORECASE,
)
_IPV4_PAT = re.compile(
    r"(?<![0-9.vV])((?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3})(?![0-9.])"
)
_IPV6_CAND_PAT = re.compile(
    r"(?<![0-9A-Fa-f:])([0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){2,7}(?:\.\d{1,3}){0,3})(?![0-9A-Fa-f:])"
)
_MAC_PAT = re.compile(
    r"(?<![0-9A-Fa-f:-])((?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2})(?![0-9A-Fa-f:-])"
)
_DATE_LIKE_PAT = re.compile(r"^(?:19|20)\d{2}[- ](?:0[1-9]|1[0-2])[- ](?:0[1-9]|[12]\d|3[01])$")


def is_valid_yymmdd(yy: str, mm: str, dd: str, gender_digit: str) -> bool:
    century = 1900 if gender_digit in "1256" else 2000
    year, month, day = century + int(yy), int(mm), int(dd)
    if not (1 <= month <= 12):
        return False
    _, last_day = calendar.monthrange(year, month)
    return 1 <= day <= last_day


def check_rrn_legacy_checksum(digits13: str) -> bool:
    weights = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
    total = sum(int(d) * w for d, w in zip(digits13[:12], weights))
    return ((11 - (total % 11)) % 10) == int(digits13[12])


def check_fgn_legacy_checksum(digits13: str) -> bool:
    weights = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
    total = sum(int(d) * w for d, w in zip(digits13[:12], weights))
    return (((11 - (total % 11)) % 10) + 2) % 10 == int(digits13[12])


def check_corp_num(digits13: str) -> bool:
    weights = [1, 2] * 6
    total = sum(int(d) * w for d, w in zip(digits13[:12], weights))
    return ((10 - (total % 10)) % 10) == int(digits13[12])


def check_luhn(digits: str) -> bool:
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def check_biz_num(digits10: str) -> bool:
    weights = [1, 3, 7, 1, 3, 7, 1, 3, 5]
    total = sum(int(d) * w for d, w in zip(digits10[:9], weights))
    total += (int(digits10[8]) * 5) // 10
    return ((10 - (total % 10)) % 10) == int(digits10[9])


def _is_corp_nearest_label(text: str, start: int) -> bool:
    """True if '법인' keyword precedes candidate within 15 chars more closely than '주민'."""
    pre = text[max(0, start - 15): start]
    corp_hits = list(CORP_KEYWORDS.finditer(pre))
    if not corp_hits:
        return False
    rrn_hits = list(RRN_KEYWORDS.finditer(pre))
    if not rrn_hits:
        return True
    return corp_hits[-1].end() > rrn_hits[-1].end()


def _extract_valid_card_span(raw_span: str) -> tuple[str, int, bool]:
    """Ensure separator consistency & trim trailing space-separated numbers via prefix Luhn."""
    candidates: list[str] = []
    if "-" in raw_span and " " in raw_span:
        candidates.append(raw_span.split(" ", 1)[0])
    parts = raw_span.split(" ")
    if len(parts) > 1:
        for k in range(len(parts), 0, -1):
            candidates.append(" ".join(parts[:k]))
    if raw_span not in candidates:
        candidates.append(raw_span)

    for cand in candidates:
        digits = re.sub(r"\D", "", cand)
        if 13 <= len(digits) <= 19 and check_luhn(digits):
            return digits, len(cand), True

    # Fallback: if mixed '-' and ' ', keep hyphen-consistent prefix for REVIEW
    fallback_span = raw_span.split(" ", 1)[0] if ("-" in raw_span and " " in raw_span) else raw_span
    digits = re.sub(r"\D", "", fallback_span)
    return digits, len(fallback_span), False


def _scan_single_pass(
    text: str,
    *,
    is_ocr_source: bool,
    redact_partial_masked: bool,
    detector_tag_suffix: str = "",
) -> list[RegexMatch]:
    results: list[RegexMatch] = []
    tag = (lambda name: f"{name}{detector_tag_suffix}")

    # 1. RRN / FGN / CORP_NUM
    matched_13_spans: set[tuple[int, int]] = set()
    for m in _ID13_PAT.finditer(text):
        yy, mm, dd, tail = m.groups()
        digits13 = f"{yy}{mm}{dd}{tail}"
        span = (m.start(), m.end())
        if _is_corp_nearest_label(text, m.start()):
            has_cs = check_corp_num(digits13)
            conf = 0.92 if has_cs else 0.50
            det = [tag("REGEX"), "CORP_CHECKSUM"] if has_cs else [tag("REGEX"), "CORP_CS_FAIL_FALLBACK"]
            results.append(
                RegexMatch(
                    "CORP_NUM",
                    "TIER_2",
                    m.start(),
                    m.end(),
                    conf,
                    det,
                    hard_positive=has_cs,
                    eligible_for_ignore=not has_cs,
                )
            )
            matched_13_spans.add(span)
            continue

        if tail[0] not in "12345678":
            continue
        ctx = text[max(0, m.start() - 20): min(len(text), m.end() + 20)]
        valid_date = is_valid_yymmdd(yy, mm, dd, tail[0])
        if not valid_date and not (is_ocr_source or RRN_KEYWORDS.search(ctx)):
            continue
        is_rrn = tail[0] in "1234"
        etype = "RRN" if is_rrn else "FGN"
        has_cs = check_rrn_legacy_checksum(digits13) if is_rrn else check_fgn_legacy_checksum(digits13)
        matched_13_spans.add(span)
        if valid_date:
            conf = 0.98 if has_cs else 0.85
            det = [tag("REGEX"), "LEGACY_CHECKSUM"] if has_cs else [tag("REGEX")]
            results.append(
                RegexMatch(etype, "TIER_1", m.start(), m.end(), conf, det, hard_positive=True)
            )
        else:
            results.append(
                RegexMatch(
                    etype,
                    "TIER_1",
                    m.start(),
                    m.end(),
                    0.60,
                    [tag("REGEX"), "OCR_DATE_FALLBACK"],
                    is_ocr_fallback_only=True,
                )
            )

    # 1b. Partial masked RRN/FGN (e.g., 900101-1******)
    for m in _RRN_PARTIAL_PAT.finditer(text):
        span = (m.start(), m.end())
        if span in matched_13_spans:
            continue
        yy, mm, dd, tail = m.groups()
        if not any(ch in tail for ch in "*xX●"):
            continue
        if not is_valid_yymmdd(yy, mm, dd, tail[0]) and not is_ocr_source:
            continue
        etype = "RRN" if tail[0] in "1234" else "FGN"
        results.append(
            RegexMatch(
                etype,
                "TIER_1",
                m.start(),
                m.end(),
                0.85 if redact_partial_masked else 0.60,
                [tag("REGEX"), "PARTIAL_MASKED"],
                is_ocr_fallback_only=not redact_partial_masked,
                hard_positive=redact_partial_masked,
            )
        )

    # 2. PASSPORT
    for m in _PASSPORT_PAT.finditer(text):
        ctx = text[max(0, m.start() - 20): min(len(text), m.end() + 20)]
        has_kw = bool(PASSPORT_KEYWORDS.search(ctx))
        # Avoid false positives on arbitrary model codes like M12345678 unless keyword or strict format
        if not has_kw and m.group(1)[0].islower():
            continue
        conf = 0.95 if has_kw else 0.78
        results.append(
            RegexMatch(
                "PASSPORT",
                "TIER_1",
                m.start(1),
                m.end(1),
                conf,
                [tag("REGEX")] + (["PASSPORT_KW"] if has_kw else []),
                is_ocr_fallback_only=not has_kw,
                hard_positive=has_kw,
            )
        )

    # 3. DRIVER_LICENSE (numeric 11~28 prefix without separators requires driver keyword to avoid Shinhan 110xxx account clash)
    for m in _DRIVER_PAT.finditer(text):
        raw_dl = m.group(1)
        is_numeric_region = raw_dl[0].isdigit()
        has_sep = bool(re.search(r"[- ]", raw_dl))
        ctx = text[max(0, m.start(1) - 20): min(len(text), m.end(1) + 20)]
        if is_numeric_region and not has_sep and not DRIVER_KEYWORDS.search(ctx):
            continue
        results.append(
            RegexMatch(
                "DRIVER_LICENSE",
                "TIER_1",
                m.start(1),
                m.end(1),
                0.95,
                [tag("REGEX")],
                hard_positive=True,
            )
        )

    # 4. CREDIT_CARD (Visa/MC/Amex 4-6-5/JCB/Diners/Discover/UnionPay/KR 9xxx)
    for m in _CARD_PAT.finditer(text):
        raw_card = m.group(1)
        # Reject RRN/FGN/CORP_NUM 6-7 format (e.g. 900101-1234567) from masquerading as a 13-digit card
        if re.fullmatch(r"\d{6}[- ]\d{7}", raw_card):
            continue
        digits, span_len, luhn_ok = _extract_valid_card_span(raw_card)
        if not (13 <= len(digits) <= 19):
            continue
        # Domestic 9xxx cards are 16 digits
        if digits.startswith("9") and len(digits) != 16:
            continue
        end_pos = m.start(1) + span_len
        ctx = text[max(0, m.start(1) - 25): min(len(text), end_pos + 25)]
        if luhn_ok:
            results.append(
                RegexMatch(
                    "CREDIT_CARD",
                    "TIER_1",
                    m.start(1),
                    end_pos,
                    0.96,
                    [tag("REGEX"), "LUHN"],
                    hard_positive=True,
                )
            )
        elif is_ocr_source or CARD_KEYWORDS.search(ctx):
            results.append(
                RegexMatch(
                    "CREDIT_CARD",
                    "TIER_1",
                    m.start(1),
                    end_pos,
                    0.55,
                    [tag("REGEX"), "LUHN_FAIL_FALLBACK"],
                    is_ocr_fallback_only=True,
                )
            )

    # 5. PHONE
    for m in _PHONE_PAT.finditer(text):
        raw_phone = m.group(1)
        digits = re.sub(r"\D", "", raw_phone)
        if any(digits.startswith(p) for p in REP_PHONE_PREFIXES):
            continue
        if len(digits) < 9 or len(digits) > 13:
            continue
        is_mobile = digits.startswith("010") or digits.startswith("8210") or digits.startswith("82010")
        conf = 0.92 if is_mobile else 0.84
        results.append(
            RegexMatch(
                "PHONE",
                "TIER_2",
                m.start(1),
                m.end(1),
                conf,
                [tag("REGEX")],
                hard_positive=is_mobile,
                eligible_for_ignore=not is_mobile,
            )
        )

    # 6. EMAIL
    for m in _EMAIL_PAT.finditer(text):
        email_val = m.group(1).lower()
        is_public = email_val.startswith(PUBLIC_EMAIL_PREFIXES)
        results.append(
            RegexMatch(
                "EMAIL",
                "TIER_2",
                m.start(1),
                m.end(1),
                0.65 if is_public else 0.93,
                [tag("REGEX")] + (["PUBLIC_EMAIL"] if is_public else []),
                hard_positive=not is_public,
                eligible_for_ignore=is_public,
            )
        )

    # 7. BIZ_NUM
    for m in _BIZ_PAT.finditer(text):
        raw_span = m.group(1)
        digits = re.sub(r"\D", "", raw_span)
        has_sep = bool(re.search(r"[- ]", raw_span))
        ctx = text[max(0, m.start(1) - 20): min(len(text), m.end(1) + 20)]
        has_kw = bool(BIZ_KEYWORDS.search(ctx))
        if not has_sep and not has_kw:
            continue
        # Avoid treating 010-xxxx-xxxx (11 digits) or 02-xxxx-xxxx as biz_num
        if digits.startswith("01"):
            continue
        if check_biz_num(digits):
            results.append(
                RegexMatch(
                    "BIZ_NUM",
                    "TIER_2",
                    m.start(1),
                    m.end(1),
                    0.94,
                    [tag("REGEX"), "BIZ_CHECKSUM"],
                    hard_positive=has_kw,
                    eligible_for_ignore=not has_kw,
                )
            )
        elif has_kw or is_ocr_source:
            results.append(
                RegexMatch(
                    "BIZ_NUM",
                    "TIER_2",
                    m.start(1),
                    m.end(1),
                    0.48,
                    [tag("REGEX"), "BIZ_CS_FAIL_FALLBACK"],
                    eligible_for_ignore=True,
                )
            )

    # 8. BANK_ACCOUNT (sep & plain, strictly horizontal separators)
    seen_acct_spans: set[tuple[int, int]] = set()
    for pat, is_plain in ((_ACCT_SEP_PAT, False), (_ACCT_PLAIN_PAT, True)):
        for m in pat.finditer(text):
            raw_span = m.group(1)
            span = (m.start(1), m.end(1))
            if span in seen_acct_spans or span in matched_13_spans:
                continue
            if _DATE_LIKE_PAT.match(raw_span):
                continue
            digits = re.sub(r"\D", "", raw_span)
            if not (10 <= len(digits) <= 16):
                continue
            ctx = text[max(0, m.start(1) - 30): min(len(text), m.end(1) + 30)]
            has_pos = bool(BANK_KEYWORDS.search(ctx))
            has_neg = bool(NON_ACCOUNT_KEYWORDS.search(ctx))
            if is_plain and not has_pos:
                continue
            seen_acct_spans.add(span)
            conflict = has_pos and has_neg
            conf = 0.90 if (has_pos and not has_neg) else (0.65 if conflict else (0.40 if has_neg else 0.55))
            dets = [tag("REGEX"), "CTX_KEYWORD"] + ([] if is_plain else ["SEP"])
            results.append(
                RegexMatch(
                    "BANK_ACCOUNT",
                    "TIER_2",
                    m.start(1),
                    m.end(1),
                    conf,
                    dets,
                    hard_positive=(has_pos and not has_neg),
                    has_conflicting_keywords=conflict,
                    eligible_for_ignore=(not has_pos) or has_neg,
                )
            )

    # 9. VEHICLE_NO
    for m in _VEHICLE_PAT.finditer(text):
        results.append(
            RegexMatch(
                "VEHICLE_NO",
                "TIER_2",
                m.start(1),
                m.end(1),
                0.90,
                [tag("REGEX")],
                hard_positive=True,
            )
        )

    # 10. DOB (separated + compact 8-digit + OCR fallback)
    matched_dob_spans: set[tuple[int, int]] = set()
    for m in _DOB_STD_PAT.finditer(text):
        span = (m.start(1), m.end(1))
        matched_dob_spans.add(span)
        results.append(
            RegexMatch(
                "DOB",
                "TIER_2",
                m.start(1),
                m.end(1),
                0.88,
                [tag("REGEX")],
                hard_positive=True,
            )
        )
    for m in _DOB_FALLBACK_PAT.finditer(text):
        span = (m.start(1), m.end(1))
        if span in matched_dob_spans:
            continue
        results.append(
            RegexMatch(
                "DOB",
                "TIER_2",
                m.start(1),
                m.end(1),
                0.55,
                [tag("REGEX"), "DOB_OCR_FALLBACK"],
                is_ocr_fallback_only=True,
                eligible_for_ignore=False,
            )
        )

    # 11. ADDRESS
    for m in _ADDRESS_PAT.finditer(text):
        results.append(
            RegexMatch(
                "ADDRESS",
                "TIER_2",
                m.start(),
                m.end(),
                0.86,
                [tag("REGEX")],
                hard_positive=True,
            )
        )

    # 12. EMP_STU_ID
    for m in _EMP_STU_PAT.finditer(text):
        results.append(
            RegexMatch(
                "EMP_STU_ID",
                "TIER_2",
                m.start(1),
                m.end(1),
                0.85,
                [tag("REGEX")],
                hard_positive=True,
            )
        )

    # 13. USER_ID
    for m in _USER_ID_PAT.finditer(text):
        results.append(
            RegexMatch(
                "USER_ID",
                "TIER_2",
                m.start(1),
                m.end(1),
                0.82,
                [tag("REGEX")],
                eligible_for_ignore=True,
            )
        )

    # 14. IPv4 / IPv6 / MAC
    for m in _IPV4_PAT.finditer(text):
        ip_str = m.group(1)
        try:
            ip_obj = ipaddress.IPv4Address(ip_str)
        except ValueError:
            continue
        if ip_obj.is_loopback or ip_obj.is_unspecified:
            continue
        pre = text[max(0, m.start(1) - 6): m.start(1)].lower()
        if "ver" in pre or pre.endswith("v"):
            continue
        results.append(
            RegexMatch(
                "IP_MAC",
                "TIER_2",
                m.start(1),
                m.end(1),
                0.84,
                [tag("REGEX"), "IPV4"],
                eligible_for_ignore=True,
            )
        )

    for m in _IPV6_CAND_PAT.finditer(text):
        tok = m.group(1)
        try:
            addr = ipaddress.IPv6Address(tok)
        except ValueError:
            continue
        if addr.is_loopback or addr.is_unspecified:
            continue
        results.append(
            RegexMatch(
                "IP_MAC",
                "TIER_2",
                m.start(1),
                m.end(1),
                0.86,
                [tag("REGEX"), "IPV6_STDLIB"],
                hard_positive=True,
            )
        )

    for m in _MAC_PAT.finditer(text):
        results.append(
            RegexMatch(
                "IP_MAC",
                "TIER_2",
                m.start(1),
                m.end(1),
                0.88,
                [tag("REGEX"), "MAC"],
                hard_positive=True,
            )
        )

    return results


def scan_rule_based(
    normalized_text: str,
    *,
    is_ocr_source: bool = False,
    redact_partial_masked: bool = True,
) -> list[RegexMatch]:
    """Scan pre-normalized text (and OCR digit-repaired copy if is_ocr_source=True)."""
    matches = _scan_single_pass(
        normalized_text,
        is_ocr_source=is_ocr_source,
        redact_partial_masked=redact_partial_masked,
    )
    if is_ocr_source:
        repaired = make_ocr_digit_repaired_copy(normalized_text)
        if repaired != normalized_text:
            seen = {(m.entity_type, m.start, m.end) for m in matches}
            for rm in _scan_single_pass(
                repaired,
                is_ocr_source=True,
                redact_partial_masked=redact_partial_masked,
                detector_tag_suffix="_OCR_REPAIR",
            ):
                if (rm.entity_type, rm.start, rm.end) not in seen:
                    matches.append(rm)
                    seen.add((rm.entity_type, rm.start, rm.end))
    return matches
