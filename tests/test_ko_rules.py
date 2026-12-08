"""Unit tests for v1.2 Rev.2 Korean rule-based detector & normalizer P0 fixes."""

from __future__ import annotations

from detectors.regex.ko_rules import scan_rule_based
from parsers.normalizer import normalize_text_with_intervals


def test_central_normalizer_no_double_nfkc_offset_drift() -> None:
    raw = "㈜테스트 ①번 신청인 주민번호 ９００１０１－１２３４５６７ 확인"
    seg = normalize_text_with_intervals(
        raw,
        segment_id="s1",
        source_id="src1",
        source_type="PDF_TEXT",
    )
    matches = scan_rule_based(seg.normalized_text)
    rrns = [m for m in matches if m.entity_type == "RRN"]
    assert len(rrns) == 1
    m = rrns[0]
    assert seg.normalized_text[m.start: m.end] == "900101-1234567"
    spans = seg.resolve_range(m.start, m.end)
    assert spans
    raw_slice = raw[spans[0].raw_start: spans[-1].raw_end]
    assert "９００１０１－１２３４５６７" in raw_slice


def test_corp_num_nearest_label_vs_rrn() -> None:
    text = "법인등록번호 110111-1234562 / 대표자 주민등록번호 900101-1234567"
    matches = scan_rule_based(text)
    by_type = {m.entity_type: text[m.start: m.end] for m in matches}
    assert by_type.get("CORP_NUM") == "110111-1234562"
    assert by_type.get("RRN") == "900101-1234567"


def test_credit_card_amex_jcb_diners_and_trailing_year_trim() -> None:
    # Amex 4-6-5 valid Luhn: 3782-822463-10005
    # Visa 16-digit valid Luhn followed by space + year: 4111-1111-1111-1111 2026
    # JCB 16-digit valid Luhn: 3530-1113-3330-0000
    text = "결제카드 3782-822463-10005 및 4111-1111-1111-1111 2026 그리고 3530-1113-3330-0000"
    matches = [m for m in scan_rule_based(text) if m.entity_type == "CREDIT_CARD"]
    vals = [text[m.start: m.end] for m in matches]
    assert "3782-822463-10005" in vals
    assert "4111-1111-1111-1111" in vals
    assert "3530-1113-3330-0000" in vals
    assert all("2026" not in v for v in vals)


def test_ipv6_compression_and_loopback_timestamp_exclusion() -> None:
    text = "서버 IPv6 2001:db8::1, 링크 fe80::1ff:fe23:4567:890a, 매핑 ::ffff:192.0.2.1, 로컬 ::1, 시각 12:34:56"
    matches = [m for m in scan_rule_based(text) if m.entity_type == "IP_MAC"]
    vals = {text[m.start: m.end] for m in matches}
    assert "2001:db8::1" in vals
    assert "fe80::1ff:fe23:4567:890a" in vals
    assert "::ffff:192.0.2.1" in vals
    assert "::1" not in vals
    assert "12:34:56" not in vals


def test_horizontal_separator_prevents_newline_tab_false_positives() -> None:
    text = "작성일 2026-12-08\n12345 품목\n열1: 123456\t열2: 789012"
    matches = [m for m in scan_rule_based(text) if m.entity_type == "BANK_ACCOUNT"]
    assert matches == []


def test_dob_compact_8digit_and_ocr_fallback() -> None:
    text = "생년월일: 19950315 / 출생일: 1988.11.23 / 생년월일: 1992-19-35"
    matches = [m for m in scan_rule_based(text, is_ocr_source=True) if m.entity_type == "DOB"]
    vals = {text[m.start: m.end] for m in matches}
    assert "19950315" in vals
    assert "1988.11.23" in vals
    assert "1992-19-35" in vals


def test_ocr_digit_repair_detects_letter_o_in_rrn() -> None:
    text = "주민번호 9O0101-1234567"
    matches = scan_rule_based(text, is_ocr_source=True)
    assert any(m.entity_type == "RRN" for m in matches)


def test_line_wrap_broken_rrn_recovered_by_central_normalizer() -> None:
    raw = "주민번호 900101-\n1234567 확인"
    seg = normalize_text_with_intervals(raw, segment_id="s2", source_id="src2", source_type="PDF_TEXT")
    matches = scan_rule_based(seg.normalized_text)
    rrns = [m for m in matches if m.entity_type == "RRN"]
    assert len(rrns) == 1
    assert seg.normalized_text[rrns[0].start: rrns[0].end] == "900101-1234567"
    spans = seg.resolve_range(rrns[0].start, rrns[0].end)
    assert len(spans) == 2


def test_shinhan_110_account_not_hijacked_by_driver_license_and_rrn_not_card() -> None:
    from detectors.dictionary.ko_dict import scan_dictionary

    text = "신청인 성명: 홍길동, 주민번호 9O0101-1234567, 예금주: 박민수입니다. 신한 110234567890"
    rules = scan_rule_based(text, is_ocr_source=True)
    types = [m.entity_type for m in rules]
    assert "RRN" in types
    assert "CREDIT_CARD" not in types
    assert "DRIVER_LICENSE" not in types
    assert any(m.entity_type == "BANK_ACCOUNT" and text[m.start: m.end] == "110234567890" for m in rules)

    dict_names = {text[m.start: m.end] for m in scan_dictionary(text) if m.entity_type == "PERSON"}
    assert "홍길동" in dict_names
    assert "박민수" in dict_names


def test_address_non_greedy_includes_ho_and_title_josa_and_no_date_newline_glue() -> None:
    from detectors.dictionary.ko_dict import scan_dictionary

    # 1. Non-greedy address must include final '호'
    addr_txt = "주소: 대구광역시 수성구 판교역로 339 245동 1720호 확인"
    addrs = [addr_txt[m.start: m.end] for m in scan_rule_based(addr_txt) if m.entity_type == "ADDRESS"]
    assert addrs == ["대구광역시 수성구 판교역로 339 245동 1720호"]

    # 2. Title + Korean Josa ('과장에게') must detect both PERSON and TITLE
    josa_txt = "본 프로젝트는 김민수 과장에게 검토를 요청했습니다."
    dhits = {(m.entity_type, josa_txt[m.start: m.end]) for m in scan_dictionary(josa_txt)}
    assert ("PERSON", "김민수") in dhits
    assert ("TITLE", "과장") in dhits

    # 3. Date followed by newline + number MUST NOT be glued into fake phone/bank account
    tbl_raw = "작성일 2023-03-21\n97204 품목\n열1: 817517\t열2: 561410"
    seg = normalize_text_with_intervals(tbl_raw, segment_id="t_tbl", source_id="s", source_type="PDF_TEXT")
    assert "2023-03-2197204" not in seg.normalized_text
    assert scan_rule_based(seg.normalized_text) == []


