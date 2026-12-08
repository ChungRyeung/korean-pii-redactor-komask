"""Korean Dictionary-Based PII Detector for Native (Zero Fine-Tuning) Baseline.

Captures structured label-anchored Korean PERSON names (e.g., '성명: 홍길동'),
title-adjacent Korean names ('홍길동 과장'), ORG labels ('소속: (주)OOO'), and
TITLE tokens with conservative non-name stopword filtering.
All matches keep eligible_for_ignore=True unless explicitly label-anchored so
Track A context verification can arbitrate ambiguous hits.
"""

from __future__ import annotations

import re

from detectors.regex.ko_rules import RegexMatch

# Top ~120 Korean family names (covers >99% of Korean population)
KOREAN_SURNAMES = (
    "김이박최정강조윤장임한오서신권황안송류전홍고문양손배백허유남심노하곽성차주우구라민진지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용"
)

# Common non-person 2~4 char Korean words starting with common surnames
NON_PERSON_STOPWORDS = {
    "김치", "김밥", "이유", "이전", "이후", "이상", "이하", "이내", "이동", "이용", "이메일", "이체",
    "박람회", "최종", "최소", "최대", "최근", "최신", "정보", "정상", "정산", "정기", "정직", "정당",
    "강남", "강북", "강서", "강동", "강원", "강조", "조치", "조회", "조건", "조항", "조합",
    "장소", "장비", "임시", "임원", "임대", "한국", "한글", "한도", "오전", "오후", "오류", "서울",
    "서류", "서명", "서식", "신규", "신청", "신고", "신용", "신분증", "신한", "권한", "권리",
    "안내", "안전", "송금", "송장", "전체", "전달", "전화", "전북", "전남", "전자", "홍보",
    "고객", "고지", "고유", "문서", "문의", "문자", "양식", "손실", "배송", "배치", "백업",
    "허용", "유효", "유형", "유출", "남성", "심사", "노출", "노동", "하단", "성명", "성별",
    "차량", "차단", "주소", "주체", "주의", "주민", "주택", "주식", "우리", "우편", "우체국",
    "구분", "구성", "구조", "민감", "민원", "진단", "진행", "지급", "지정", "지원", "지역",
    "원본", "원천", "방식", "방화벽", "공지", "공용", "공급자", "현황", "현재", "변환", "여권",
    "여부", "추가", "추출", "도장", "소속", "소재지", "소송", "선정", "설계", "설명", "관리",
    "관계", "계좌", "계약", "기관", "기업", "기준", "기본", "기록", "반출", "금지", "금액",
    "확인", "확정", "인적", "인사", "인증", "개인", "본인", "대상", "담당", "대표", "신청인",
    "예금주", "피고인", "환자", "직원", "성함", "이름", "연락처", "생년월일", "사업자", "법인",
}

TITLE_WORDS = (
    "대표이사|부사장|전무|상무|이사|본부장|실장|센터장|팀장|부장|차장|과장|대리|주임|사원|연구원|선임|책임|수석|교수|박사|원장|소장|국장|계장|주무관|사무관"
)

_JOSA_BOUNDARY = r"(?=(?:입니다|이에요|예요|에게|께서|으로|로부터|부터|까지|처럼|보다|로|은|는|이|가|의|을|를|과|와|도|만|님|씨)?(?![가-힣]))"

_PERSON_LABEL_PAT = re.compile(
    rf"(?:성명|이름|성함|신청인|예금주|대표자|대표이사|담당자|작성자|수신인|발신인|환자명|대상자|계약자|피보험자|지원자)[ ]*[:：]?[ ]*(?!(?:성명|이름|성함|신청인|예금주|대표자|대표이사|담당자|연락처|주민|주소|생년월일))([{KOREAN_SURNAMES}][가-힣]{{1,2}}){_JOSA_BOUNDARY}"
)
_PERSON_TITLE_PAT = re.compile(
    rf"(?<![가-힣])([{KOREAN_SURNAMES}][가-힣]{{1,2}})[ ]*({TITLE_WORDS}|님|씨){_JOSA_BOUNDARY}"
)
_ORG_LABEL_PAT = re.compile(
    r"(?:소속|근무처|회사명|기관명|상호|거래처|법인명)[ ]*[:：][ ]*((?:\(주\)|주식회사[ ]?)?[가-힣A-Za-z0-9·&() ]{2,25}?)(?=[ ]*(?:[\n,|/]|직급|직함|부서|연락처|전화|주소|성명|대표|$))"
)
_TITLE_LABEL_PAT = re.compile(
    rf"(?:직함|직급|직책)[ ]*[:：][ ]*({TITLE_WORDS}){_JOSA_BOUNDARY}"
)


def scan_dictionary(normalized_text: str) -> list[RegexMatch]:
    """Scan structured Korean label/title-anchored PERSON, ORG, TITLE candidates."""
    results: list[RegexMatch] = []
    seen_person: set[tuple[int, int]] = set()

    # 1. Explicit label-anchored PERSON (e.g., "성명: 홍길동")
    for m in _PERSON_LABEL_PAT.finditer(normalized_text):
        name = m.group(1)
        if name in NON_PERSON_STOPWORDS:
            continue
        span = (m.start(1), m.end(1))
        seen_person.add(span)
        results.append(
            RegexMatch(
                entity_type="PERSON",
                risk_tier="TIER_2",
                start=span[0],
                end=span[1],
                confidence=0.88,
                detectors=["DICTIONARY", "LABEL_ANCHOR"],
                hard_positive=True,
                eligible_for_ignore=False,
            )
        )

    # 2. Name + Korean Title/Honorific (e.g., "홍길동 과장", "김철수 님")
    for m in _PERSON_TITLE_PAT.finditer(normalized_text):
        name = m.group(1)
        title = m.group(2)
        if name in NON_PERSON_STOPWORDS:
            continue
        p_span = (m.start(1), m.end(1))
        if p_span not in seen_person:
            seen_person.add(p_span)
            results.append(
                RegexMatch(
                    entity_type="PERSON",
                    risk_tier="TIER_2",
                    start=p_span[0],
                    end=p_span[1],
                    confidence=0.80,
                    detectors=["DICTIONARY", "TITLE_ADJACENT"],
                    hard_positive=False,
                    eligible_for_ignore=True,
                )
            )
        if title not in ("님", "씨"):
            results.append(
                RegexMatch(
                    entity_type="TITLE",
                    risk_tier="TIER_2",
                    start=m.start(2),
                    end=m.end(2),
                    confidence=0.78,
                    detectors=["DICTIONARY", "PERSON_ADJACENT"],
                    hard_positive=False,
                    eligible_for_ignore=True,
                )
            )

    # 3. Label-anchored ORG
    for m in _ORG_LABEL_PAT.finditer(normalized_text):
        val = m.group(1).strip()
        if len(val) < 2 or val in NON_PERSON_STOPWORDS:
            continue
        start = m.start(1)
        end = start + len(val)
        results.append(
            RegexMatch(
                entity_type="ORG",
                risk_tier="TIER_2",
                start=start,
                end=end,
                confidence=0.76,
                detectors=["DICTIONARY", "ORG_LABEL"],
                hard_positive=False,
                eligible_for_ignore=True,
            )
        )

    # 4. Label-anchored TITLE
    for m in _TITLE_LABEL_PAT.finditer(normalized_text):
        results.append(
            RegexMatch(
                entity_type="TITLE",
                risk_tier="TIER_2",
                start=m.start(1),
                end=m.end(1),
                confidence=0.75,
                detectors=["DICTIONARY", "TITLE_LABEL"],
                hard_positive=False,
                eligible_for_ignore=True,
            )
        )

    return results
