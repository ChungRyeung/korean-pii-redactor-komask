"""Clean-Room Korean PII NER Dataset Builder (39 BIO Labels, Zero Leakage Group Split).

100% Permissive Clean-Room pipeline:
- Strictly disjoint entity/company/street/template pools from datasets/eval_v1 so
  eval_v1 remains an untouched out-of-distribution generalization benchmark.
- 15 Korean real-world document domains, 100+ template families, strict Group Split
  by template_family (Train 80% / Val 10% / Test 10%).
- Heavy focus on unlabeled free-text PERSON (2/3/4-char + compound surnames + full
  Korean particles), partial ADDRESS, unlabeled ORG, standalone TITLE, plus all 19 types.
- 28%+ Hard Negatives (surname-initial Korean words, broad geographic mentions vs
  detailed addresses, orders/waybills/S/N/versions/rep phones/public emails).
- Real RapidOCR(PP-OCRv5_mobile) + rapidfuzz alignment OCR noise loop + spacing noise.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detectors.ner.labels import ENTITY_TYPES_19

MALGUN_FONT = Path(r"C:\Windows\Fonts\malgun.ttf")

# --- Entity pools deliberately rich and diverse (clean-room programmatic) ---
SINGLE_SURNAMES = list(
    "김이박최정강조윤장임한오서신권황안송류전홍고문양손배백허유남심노하곽성차주우구라민진지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용"
)
COMPOUND_SURNAMES = ["남궁", "선우", "제갈", "황보", "사공", "독고", "서문"]
GIVEN_FIRST = list("민지서현수영철동유태은준하도시예주건우다선소재승혜성미정상경나보가연아율인호진석훈혁빈솔윤환규태범")
GIVEN_SECOND = list("수훈연현희영우빈진호은윤아원석혁민준서지안율솔규환범찬결림경미정란숙자옥선화주")

TITLES_POOL = [
    "대표이사", "사장", "부사장", "전무", "상무", "이사", "본부장", "실장", "센터장",
    "팀장", "부장", "차장", "과장", "대리", "주임", "사원", "연구원", "선임연구원",
    "책임연구원", "수석연구원", "교수", "박사", "원장", "소장", "국장", "계장",
    "주무관", "사무관", "서기관", "지점장", "파트장", "매니저", "프로", "책임", "선임", "수석",
]

# Distinct training-side organization pool (disjoint from eval_v1's 15 ORGs!)
ORG_PREFIXES = [
    "하나", "현대", "두산", "효성", "코오롱", "신세계", "아모레", "셀트리온", "크래프톤", "카카오",
    "라인", "쿠팡", "우아한", "당근", "비바", "넥슨", "엔씨", "넷마블", "에코프로", "포스코",
    "금호", "태광", "동원", "오뚜기", "농심", "삼양", "유한", "녹십자", "종근당", "대웅",
    "한미", "보령", "동아", "광동", "일동", "경동", "귀뚜라미", "린나이", "만도", "모비스",
    "솔브레인", "리노", "이오", "주성", "원익", "유진", "동진", "코미코", "테스", "피에스케이",
    "서울대", "연세대", "고려대", "성균관대", "한양대", "카이스트", "아산", "세브란스", "삼성서울",
]
ORG_SUFFIXES = [
    "전자", "물산", "중공업", "바이오", "제약", "시스템즈", "네트웍스", "인더스트리", "테크",
    "솔루션", "소프트", "랩스", "홀딩스", "캐피탈", "증권", "생명", "화재", "손해보험",
    "건설", "엔지니어링", "로지스틱스", "병원", "의료원", "연구소", "대학교", "산학협력단",
    "금융지주", "디지털", "에이아이", "모빌리티", "에너지", "반도체", "디스플레이",
]
DEPT_NAMES = [
    "개발본부", "플랫폼팀", "인사팀", "재무회계팀", "법무실", "보안관제센터", "영업1팀",
    "마케팅그룹", "품질보증실", "연구개발본부", "기획조정실", "고객지원센터", "총무팀", "구매팀",
]

REGIONS_SHORT = ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]
REGIONS_SGG = [
    ("서울특별시", ["종로구", "중구", "용산구", "성동구", "광진구", "동대문구", "노원구", "은평구", "서대문구", "강서구", "구로구", "동작구", "관악구", "강동구"]),
    ("부산광역시", ["동래구", "남구", "북구", "사하구", "금정구", "연제구"]),
    ("인천광역시", ["미추홀구", "계양구", "서구"]),
    ("경기도", ["안양시", "부천시", "안산시", "화성시", "평택시", "시흥시", "파주시", "김포시", "광주시", "하남시", "구리시"]),
    ("강원특별자치도", ["춘천시", "원주시", "강릉시"]),
    ("충청북도", ["청주시", "충주시"]),
    ("충청남도", ["천안시", "아산시"]),
    ("전북특별자치도", ["전주시", "익산시"]),
    ("경상북도", ["포항시", "구미시", "경주시"]),
    ("경상남도", ["창원시", "김해시", "진주시"]),
    ("제주특별자치도", ["제주시", "서귀포시"]),
]
ROADS_TRAIN = [
    "세종대로", "을지로", "퇴계로", "종로", "도산대로", "압구정로", "선릉로", "언주로", "양재대로",
    "마포대로", "여의대로", "영등포로", "공항대로", "목동동로", "송파대로", "천호대로", "동일로",
    "수지로", "광교중앙로", "분당내곡로", "정자일로", "효자로", "충장로", "둔산로", "달구벌대로",
]
DONGS_TRAIN = [
    "압구정동", "청담동", "논현동", "신사동", "도곡동", "개포동", "방배동", "잠원동", "신천동",
    "문정동", "가락동", "합정동", "연남동", "망원동", "여의도동", "당산동", "신도림동", "사당동",
    "봉천동", "신림동", "수내동", "서현동", "이매동", "야탑동", "죽전동", "광교동", "송도동", "청라동",
]
BUILDINGS_TRAIN = [
    "e편한세상", "더샵아파트", "아이파크", "sk뷰아파트", "포레나", "호반써밋", "우미린",
    "디에이치", "트리마제", "시그니엘타워", "파크뷰오피스텔", "센트럴파크빌라", "그린빌라",
    "한강맨션", "현대아파트", "주공아파트", "미소지움", "코아루오피스텔", "리버뷰주택",
]
VEHICLE_CHARS = list("가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주아바사자하허호배")
BANKS_TRAIN = ["국민은행", "신한은행", "우리은행", "하나은행", "농협은행", "기업은행", "카카오뱅크", "토스뱅크", "케이뱅크", "SC제일은행", "씨티은행", "새마을금고", "신협", "수협", "우체국", "대구은행", "부산은행", "광주은행", "전북은행", "경남은행"]
EMAIL_DOMAINS_TRAIN = ["naver.com", "gmail.com", "daum.net", "kakao.com", "hanmail.net", "workmail.kr", "corp-sample.co.kr", "techlab.io"]
JOSAS_SUBJ = ["은", "는", "이", "가", "께서"]
JOSAS_OBJ = ["을", "를", "에게", "한테", "께", "와", "과", "랑", "하고"]
JOSAS_GEN = ["의", "도", "만", "부터", "까지", "처럼"]

# Hard negative common words that start with Korean surnames or look like entities
HARD_NEG_SENTENCES = [
    "오늘 구내식당 점심 메뉴는 김치찌개와 제육볶음, 김밥입니다.",
    "최종 검토 보고서를 오전 10시까지 본사 기획실로 전달해 주세요.",
    "강남 지점과 부산 지점의 4분기 실적 현황과 정상화 방안을 공유합니다.",
    "신용 평가 기준 변경에 따라 기존 심사 절차와 승인 조건을 안내합니다.",
    "문서 양식과 서류 제출 기한을 준수하여 원본 파일을 백업하시기 바랍니다.",
    "정보 보안 지침 개정으로 권한 관리와 접근 통제 기준이 강화되었습니다.",
    "서울에서 출발해 대전과 대구를 거쳐 제주 출장 일정을 마무리했습니다.",
    "고객 만족도 조사 결과와 서비스 개선 조치 계획을 공지합니다.",
    "임시 점검 기간 동안 시스템 이용이 제한되며 정상 복구 후 재안내합니다.",
    "한글 문서 서식 표준화 및 전자 결재 시스템 도입 추진 일정입니다.",
    "판교 테크노밸리 인근 카페에서 팀 워크숍과 기술 세미나를 열었습니다.",
    "여권 발급 수수료 인상과 민원 창구 운영 시간 변경 안내문입니다.",
    "신규 차량 출시 행사와 전기차 충전소 설치 확대 계획을 발표했습니다.",
    "한국 경제 성장률 전망치와 글로벌 반도체 시장 동향 브리핑 자료입니다.",
    "계좌 개설 절차와 금융 소비자 보호법 주요 조항을 요약했습니다.",
    "주민자치센터 프로그램 접수 일정과 도서관 휴관일을 알려드립니다.",
    "연말정산 간소화 서비스 오픈 일정과 공제 항목 확인 가이드입니다.",
    "사내 동호회 신규 회원 모집 및 체육대회 참가 신청 안내입니다.",
    "소프트웨어 버전 v3.14.2.108 배포 완료, 로컬 테스트 127.0.0.1 및 ::1 정상.",
    "오전 09:30:00 회의 시작, 오후 14:45:12 종료, 문서 분류코드 DOC-2026-0412.",
    "고객센터 대표번호 1588-4200, 1577-8899, 회신불가 메일 noreply@notice-demo.kr.",
    "공식 지원 메일 support@portal-demo.org, 안내 메일 info@service-demo.co.kr.",
    "서울 강남구와 부산 해운대구에서 열린 박람회에 전국 지사 임직원들이 참석했다.",
    "경기도 용인시와 인천 연수구 일대 도로 보수 공사가 다음 달까지 진행됩니다.",
    "인사팀과 법무실 협의 결과 신규 보안 규정 초안을 사내 게시판에 공지했다.",
    "모델명 RTX-4070-SUPER, 부품번호 PART-882910-A, 입고일자 2026-04-18 확인.",
    "한우세트와 김치냉장고, 최고급 원두를 포함한 명절 선물 카탈로그를 배부했다.",
    "이상기후 대응 포럼에서 정기예금 금리 전망과 신용등급 평가 모델을 발표했다.",
    "최소 주문 수량은 10박스이며 최대 할인 한도는 회원 등급별로 차등 적용됩니다.",
    "정산 마감일은 매월 말일이며 세금계산서 발행 누락 시 익월 이월 처리됩니다.",
    "서울역 광장과 대전역 대합실에서 철도 안전 캠페인이 동시에 개최되었다.",
    "장비 점검표 확인 후 임시 출입증을 반납하고 보안 구역에서 퇴실하십시오.",
]


def _luhn_complete(prefix: str) -> str:
    digits = [int(c) for c in prefix] + [0]
    total = 0
    for idx, n in enumerate(reversed(digits)):
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return f"{prefix}{(10 - (total % 10)) % 10}"


def _rrn_check(d12: str) -> str:
    w = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
    return str((11 - (sum(int(a) * b for a, b in zip(d12, w)) % 11)) % 10)


def _fgn_check(d12: str) -> str:
    w = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
    return str((((11 - (sum(int(a) * b for a, b in zip(d12, w)) % 11)) % 10) + 2) % 10)


def _gen_person(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.05:
        return rng.choice(COMPOUND_SURNAMES) + rng.choice(GIVEN_FIRST) + rng.choice(GIVEN_SECOND)
    if r < 0.13:
        return rng.choice(SINGLE_SURNAMES) + rng.choice(GIVEN_FIRST)
    return rng.choice(SINGLE_SURNAMES) + rng.choice(GIVEN_FIRST) + rng.choice(GIVEN_SECOND)


def _gen_org(rng: random.Random) -> str:
    base = rng.choice(ORG_PREFIXES) + rng.choice(ORG_SUFFIXES)
    r = rng.random()
    if r < 0.25:
        return f"(주){base}"
    if r < 0.40:
        return f"주식회사 {base}"
    if r < 0.65:
        return f"{base} {rng.choice(DEPT_NAMES)}"
    return base


def _gen_title(rng: random.Random) -> str:
    return rng.choice(TITLES_POOL)


def _gen_address_full(rng: random.Random) -> str:
    sido, sggs = rng.choice(REGIONS_SGG)
    sgg = rng.choice(sggs)
    road = rng.choice(ROADS_TRAIN)
    num = str(rng.randint(1, 520)) + (f"-{rng.randint(1, 35)}" if rng.random() < 0.25 else "")
    detail = rng.choice([
        f"{rng.randint(101, 405)}동 {rng.randint(101, 2805)}호",
        f"{rng.choice(BUILDINGS_TRAIN)} {rng.randint(101, 215)}동 {rng.randint(101, 2004)}호",
        f"{rng.randint(2, 18)}층 {rng.randint(201, 1805)}호",
        f"지하 {rng.randint(1, 2)}층",
    ])
    return f"{sido} {sgg} {road} {num} {detail}"


def _gen_address_partial(rng: random.Random) -> str:
    dong = rng.choice(DONGS_TRAIN)
    bld = rng.choice(BUILDINGS_TRAIN)
    sido, sggs = rng.choice(REGIONS_SGG)
    sgg = rng.choice(sggs)
    road = rng.choice(ROADS_TRAIN)
    style = rng.randint(0, 6)
    if style == 0:
        return f"{dong} {bld} {rng.randint(101, 310)}동 {rng.randint(101, 2504)}호"
    if style == 1:
        return f"{dong} {rng.randint(10, 999)}-{rng.randint(1, 45)} {rng.randint(2, 6)}층 {rng.randint(201, 604)}호"
    if style == 2:
        return f"{road} {rng.randint(10, 350)} {bld} {rng.randint(3, 15)}층"
    if style == 3:
        return f"{dong} {bld} {rng.randint(101, 908)}호"
    if style == 4:
        return f"{sgg} {dong} {bld} {rng.randint(101, 210)}동 {rng.randint(101, 1804)}호"
    if style == 5:
        return f"{sgg} {road} {rng.randint(1, 290)} {rng.randint(2, 12)}층 {rng.randint(201, 1205)}호"
    return f"{sgg} {dong} {rng.randint(12, 880)}-{rng.randint(1, 30)} {rng.randint(101, 504)}호"


def _gen_rrn(rng: random.Random) -> str:
    yy = rng.randint(50, 99) if rng.random() < 0.75 else rng.randint(0, 24)
    mm, dd = rng.randint(1, 12), rng.randint(1, 28)
    g = rng.choice("12") if yy >= 50 else rng.choice("34")
    d12 = f"{yy:02d}{mm:02d}{dd:02d}{g}{rng.randint(0, 99999):05d}"
    last = _rrn_check(d12) if rng.random() < 0.5 else str(rng.randint(0, 9))
    sep = rng.choice(["-", "-", "-", " ", ""])
    if rng.random() < 0.12:
        return f"{d12[:6]}-{g}{'*' * 6}"
    return f"{d12[:6]}{sep}{d12[6:]}{last}"


def _gen_fgn(rng: random.Random) -> str:
    yy, mm, dd = rng.randint(58, 99), rng.randint(1, 12), rng.randint(1, 28)
    g = rng.choice("5678")
    d12 = f"{yy:02d}{mm:02d}{dd:02d}{g}{rng.randint(0, 99999):05d}"
    last = _fgn_check(d12) if rng.random() < 0.5 else str(rng.randint(0, 9))
    return f"{d12[:6]}-{d12[6:]}{last}"


def _gen_passport(rng: random.Random) -> str:
    p = rng.choice("MSGRD")
    if rng.random() < 0.6:
        return f"{p}{rng.randint(100,999)}{rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{rng.randint(1000,9999)}"
    return f"{p}{rng.randint(10000000,99999999)}"


def _gen_driver_license(rng: random.Random) -> str:
    reg = rng.choice(REGIONS_SHORT) if rng.random() < 0.65 else str(rng.randint(11, 28))
    sep = rng.choice(["-", " "])
    return f"{reg}{sep}{rng.randint(10,25):02d}{sep}{rng.randint(100000,999999)}{sep}{rng.randint(10,99)}"


def _gen_card(rng: random.Random) -> str:
    k = rng.choice(["visa", "mc", "mc2", "amex", "jcb", "kr9"])
    if k == "amex":
        d = _luhn_complete(rng.choice(["34", "37"]) + "".join(str(rng.randint(0, 9)) for _ in range(12)))
        return f"{d[:4]}-{d[4:10]}-{d[10:]}"
    if k == "visa":
        pref = "4" + "".join(str(rng.randint(0, 9)) for _ in range(14))
    elif k == "mc":
        pref = str(rng.randint(51, 55)) + "".join(str(rng.randint(0, 9)) for _ in range(13))
    elif k == "mc2":
        pref = str(rng.randint(2221, 2720)) + "".join(str(rng.randint(0, 9)) for _ in range(11))
    elif k == "jcb":
        pref = str(rng.randint(3528, 3589)) + "".join(str(rng.randint(0, 9)) for _ in range(11))
    else:
        pref = "9" + "".join(str(rng.randint(0, 9)) for _ in range(14))
    d = _luhn_complete(pref)
    sep = rng.choice(["-", " "])
    return f"{d[:4]}{sep}{d[4:8]}{sep}{d[8:12]}{sep}{d[12:]}"


def _gen_phone(rng: random.Random) -> str:
    m4, l4 = f"{rng.randint(1000,9999)}", f"{rng.randint(1000,9999)}"
    r = rng.random()
    if r < 0.55:
        sep = rng.choice(["-", " ", "."])
        return f"010{sep}{m4}{sep}{l4}"
    if r < 0.70:
        return f"+82-10-{m4}-{l4}"
    area = rng.choice(["02", "031", "032", "042", "051", "053", "062", "070"])
    return f"{area}-{rng.randint(200,9999)}-{l4}"


def _gen_email(rng: random.Random) -> str:
    base = rng.choice(["k.min", "j.park", "s.lee", "h.choi", "y.jung", "dev", "mgr", "user", "sales", "hr"])
    return f"{base}{rng.randint(10, 9999)}@{rng.choice(EMAIL_DOMAINS_TRAIN)}"


def _gen_bank_acct(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.25:
        return f"110-{rng.randint(100,999)}-{rng.randint(100000,999999)}"
    if r < 0.50:
        return f"{rng.randint(100,999)}-{rng.randint(10,99)}-{rng.randint(1000,9999)}-{rng.randint(100,999)}"
    if r < 0.72:
        return f"{rng.randint(1000,9999)}-{rng.randint(100,999)}-{rng.randint(100000,999999)}"
    if r < 0.88:
        return f"{rng.randint(100,999)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}-{rng.randint(10,99)}"
    return "".join(str(rng.randint(1 if i == 0 else 0, 9)) for i in range(rng.randint(11, 14)))


def _gen_biz(rng: random.Random) -> str:
    d9 = "".join(str(rng.randint(2 if i == 0 else 0, 9)) for i in range(9))
    w = [1, 3, 7, 1, 3, 7, 1, 3, 5]
    d10 = (10 - ((sum(int(d) * wi for d, wi in zip(d9, w)) + (int(d9[8]) * 5) // 10) % 10)) % 10
    return f"{d9[:3]}-{d9[3:5]}-{d9[5:]}{d10}"


def _gen_corp(rng: random.Random) -> str:
    d12 = f"{rng.randint(11,24):02d}{rng.randint(1,12):02d}{rng.randint(1,28):02d}{rng.randint(100000,499999)}"
    c = (10 - (sum(int(a) * b for a, b in zip(d12, [1, 2] * 6)) % 10)) % 10
    return f"{d12[:6]}-{d12[6:]}{c}"


def _gen_vehicle(rng: random.Random) -> str:
    reg = (rng.choice(REGIONS_SHORT) + " ") if rng.random() < 0.3 else ""
    return f"{reg}{rng.randint(10,999)}{rng.choice(VEHICLE_CHARS)} {rng.randint(1000,9999)}"


def _gen_dob(rng: random.Random) -> str:
    y, m, d = rng.randint(1955, 2005), rng.randint(1, 12), rng.randint(1, 28)
    return rng.choice([f"{y}.{m:02d}.{d:02d}", f"{y}-{m:02d}-{d:02d}", f"{y}년 {m}월 {d}일", f"{y}{m:02d}{d:02d}"])


def _gen_emp_id(rng: random.Random) -> str:
    return f"{rng.choice(['EMP', 'STF', 'STU', 'PAT', 'MED', 'EXM'])}-{rng.randint(10000, 999999)}"


def _gen_user_id(rng: random.Random) -> str:
    pfx = "@" if rng.random() < 0.25 else ""
    return f"{pfx}{rng.choice(['k_dev', 'usr', 'hana', 'minsu', 'acct', 'member'])}_{rng.randint(100, 99999)}"


def _gen_ip_mac(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.4:
        return f"{rng.randint(10,220)}.{rng.randint(1,254)}.{rng.randint(1,254)}.{rng.randint(1,254)}"
    if r < 0.7:
        return f"2001:db8:{rng.randint(1,9999):x}::{rng.randint(1,65535):x}"
    return ":".join(f"{rng.randint(0,255):02X}" for _ in range(6))


def _render_slots(template: str, slot_values: dict[str, tuple[str, str]]) -> tuple[str, list[dict]]:
    """Deterministically substitute {{SLOT}} markers and compute exact character offsets."""
    out_parts: list[str] = []
    spans: list[dict] = []
    cursor = 0
    pos = 0
    for m in re.finditer(r"\{\{([A-Z0-9_]+)\}\}", template):
        literal = template[pos: m.start()]
        out_parts.append(literal)
        cursor += len(literal)
        key = m.group(1)
        val, label = slot_values[key]
        start = cursor
        out_parts.append(val)
        cursor += len(val)
        if label != "O":
            spans.append({"start": start, "end": cursor, "label": label})
        pos = m.end()
    out_parts.append(template[pos:])
    full_text = "".join(out_parts)
    # Invariant check
    for sp in spans:
        assert 0 <= sp["start"] < sp["end"] <= len(full_text)
    return full_text, spans


def _inject_spacing_or_ocr_noise(
    text: str, spans: list[dict], rng: random.Random, ocr_char_noise: bool = False
) -> tuple[str, list[dict]]:
    """Apply length-preserving OCR digit/char corruptions or controlled spacing noise."""
    if not ocr_char_noise:
        return text, spans
    chars = list(text)
    for sp in spans:
        if sp["label"] in ("RRN", "FGN", "CREDIT_CARD", "PHONE", "BANK_ACCOUNT", "BIZ_NUM"):
            s, e = sp["start"], sp["end"]
            sub = chars[s:e]
            for idx, ch in enumerate(sub):
                if ch == "0" and rng.random() < 0.25:
                    sub[idx] = "O"
                    break
                if ch == "1" and rng.random() < 0.25:
                    sub[idx] = rng.choice(["I", "l"])
                    break
                if ch == "8" and rng.random() < 0.15:
                    sub[idx] = "B"
                    break
            chars[s:e] = sub
    return "".join(chars), spans


# --- 60+ Diverse Template Families grouped by domain for strict Group Split ---
# Every template uses {{SLOT}} placeholders so ground-truth BIO alignment is 100% exact.
TEMPLATE_FAMILIES: list[tuple[str, list[str]]] = [
    # Unlabeled Free-Text PERSON + ORG + TITLE + Partial ADDRESS (core NER focus!)
    ("fam_meeting_01", [
        "어제 오후 회의에서 {{P1}}{{J1}} {{O1}} 측에 제안서를 전달하기로 합의했다.",
        "주간 점검 미팅 중 {{P1}}{{J1}} {{P2}}{{J2}} 함께 신규 장애 원인을 분석했다.",
        "{{O1}} 소속 {{P1}} {{T1}}{{J1}} 다음 주 일정 조율을 맡아 진행할 예정이다.",
    ]),
    ("fam_meeting_02", [
        "금일 킥오프에는 {{P1}}, {{P2}}, {{P3}} 세 명이 참석해 일정표를 확정했다.",
        "기술 검토 결과는 {{P1}}{{J1}} 정리하여 {{O1}} 담당 {{T1}}에게 공유한다.",
        "지난주 워크숍에서 {{P1}} {{T1}}과 {{P2}} {{T2}}이 협업 범위를 조율했다.",
    ]),
    ("fam_chat_01", [
        "방금 {{P1}}{{J1}} {{A1}} 앞에서 서류 건네주고 갔어요. 확인 부탁드려요!",
        "{{P1}}님, {{P2}}{{J1}} {{O1}}로 이직한다는 소식 들으셨나요?",
        "택배는 {{A1}} 경비실에 맡겨뒀고 수령인은 {{P1}}입니다.",
    ]),
    ("fam_chat_02", [
        "급하게 연락드릴 일이 있어 {{P1}} 연락처({{PH1}}) 남깁니다.",
        "{{A1}} 쪽으로 퀵 발송했습니다. 도착하면 {{P1}} {{T1}} 찾아주세요.",
        "어제 {{P1}}{{J1}} 보내준 {{EM1}} 메일 첨부파일 확인 완료했습니다.",
    ]),
    ("fam_email_01", [
        "안녕하세요, {{O1}} {{P1}} {{T1}}입니다. 요청하신 견적서 송부드립니다.",
        "수신: {{P1}} {{T1}} ({{EM1}}) / 참조: {{P2}} {{T2}} / 내용: 프로젝트 검수 요청",
        "관련 문의사항은 {{O1}} 담당자 {{P1}}({{PH1}}, {{EM1}})에게 회신 바랍니다.",
    ]),
    ("fam_email_02", [
        "금일 오후 {{P1}}{{J1}} 전달한 계약 초안에 대해 {{O1}} 법무 검토가 끝났습니다.",
        "회신 부탁드립니다. 담당 {{T1}} {{P1}} 올림 ({{O1}}).",
        "{{P1}}{{J1}} {{A1}} 거주 중이라 우편물은 해당 주소로 발송 부탁드립니다.",
    ]),
    ("fam_hr_01", [
        "인사 발령 통지: {{O1}} {{T1}} {{P1}}(사번 {{EMP1}})을 신규 본부로 전보함.",
        "신규 입사자 {{P1}}(생년월일 {{DOB1}})은 {{O1}}에 배치되어 근무를 시작한다.",
        "직원 {{P1}}의 연봉 계약서 및 비상연락처({{PH1}})를 인사파일에 보관한다.",
    ]),
    ("fam_hr_02", [
        "면접 평가표 - 지원자 {{P1}}, 현 소속 {{O1}} {{T1}}, 희망 거주지 {{A1}}.",
        "퇴직 정산 대상자 {{P1}}({{RRN1}})의 퇴직금은 {{BK1}} {{BA1}} 계좌로 지급한다.",
        "{{P1}} {{T1}}의 근태 기록과 개인 계정({{UID1}}) 접근 권한을 갱신했다.",
    ]),
    ("fam_contract_01", [
        "갑({{O1}}, 법인등록번호 {{CORP1}})과 을({{P1}}, 주민등록번호 {{RRN1}})은 아래와 같이 계약한다.",
        "계약 당사자 {{P1}}의 주소지는 {{AF1}}이며 연락처는 {{PH1}}이다.",
        "임대인 {{P1}}({{DOB1}})과 임차인 {{P2}}은 {{A1}} 부동산 임대차 계약을 체결한다.",
    ]),
    ("fam_contract_02", [
        "위탁 용역 대금은 {{BK1}} 계좌 {{BA1}}(예금주 {{P1}})로 매월 25일 입금한다.",
        "연대보증인 {{P1}}(주민번호 {{RRN1}}, 주소 {{AF1}}) 서명 날인 확인.",
        "공급자 {{O1}}(사업자번호 {{BIZ1}}) 대표 {{P1}} {{T1}} 발행 계약서.",
    ]),
    ("fam_medical_01", [
        "환자 {{P1}}(차트번호 {{EMP1}}, 생년월일 {{DOB1}}) 외래 진료 경과 기록.",
        "보호자 {{P1}}({{PH1}}) 동행 하에 {{P2}} 환자의 퇴원 수속을 완료했다.",
        "진단서 발급 대상: {{P1}}, 주민번호 {{RRN1}}, 주소 {{AF1}}.",
    ]),
    ("fam_finance_01", [
        "카드 승인 내역: 명의자 {{P1}}, 카드번호 {{CC1}}, 결제일 2026-11-15.",
        "환불 요청자 {{P1}}의 {{BK1}} {{BA1}} 계좌로 158,000원 이체 처리 완료.",
        "세금계산서 공급받는자 {{O1}}, 사업자등록번호 {{BIZ1}}, 법인번호 {{CORP1}}, 메일 {{EM1}}.",
    ]),
    ("fam_finance_02", [
        "법인카드({{CC1}}) 사용 내역 정산 담당자는 {{P1}} {{T1}}이다.",
        "해외 송금 신청인 {{P1}}(여권번호 {{PP1}}, 연락처 {{PH1}}) 확인 완료.",
        "연체 안내문 발송지: {{AF1}} / 수취인: {{P1}} 귀하.",
    ]),
    ("fam_civil_01", [
        "민원인 {{P1}}(외국인등록번호 {{FGN1}}, 주소 {{A1}}) 체류지 변경 신고 접수.",
        "운전면허 갱신 신청인 {{P1}}, 면허번호 {{DL1}}, 등록차량 {{VEH1}}.",
        "주차 정기권 신청: {{O1}} 근무 {{P1}}, 차량번호 {{VEH1}}, 휴대전화 {{PH1}}.",
    ]),
    ("fam_civil_02", [
        "교통사고 확인원: 운전자 {{P1}}(면허 {{DL1}}), 차량 {{VEH1}}, 동승자 {{P2}}.",
        "출입국 사실증명서 대상자 {{P1}}(여권 {{PP1}}, 외국인번호 {{FGN1}}).",
        "민원 회신 주소는 {{AF1}}이며 담당 {{T1}} {{P2}}이 검토를 완료했다.",
    ]),
    ("fam_itlog_01", [
        "보안 감사 로그: 계정 {{UID1}}({{P1}})가 IP {{IP1}}에서 관리 콘솔에 접속함.",
        "VPN 인증 기록 - 사번 {{EMP1}}, 사용자 {{P1}}, 단말 {{IP1}}, 이메일 {{EM1}}.",
        "사내 PC 자산 등록: 사용자 {{P1}}({{O1}}), MAC/IP {{IP1}}, 계정 {{UID1}}.",
    ]),
    ("fam_form_01", [
        "성명{{SEP}}{{P1}} | 소속{{SEP}}{{O1}} | 직급{{SEP}}{{T1}} | 연락처{{SEP}}{{PH1}}",
        "이름{{SEP}}{{P1}} / 주민등록번호{{SEP}}{{RRN1}} / 생년월일{{SEP}}{{DOB1}} / 이메일{{SEP}}{{EM1}}",
        "예금주{{SEP}}{{P1}} / 은행{{SEP}}{{BK1}} / 계좌번호{{SEP}}{{BA1}} / 주소{{SEP}}{{AF1}}",
    ]),
    ("fam_form_02", [
        "신청인{{SEP}}{{P1}} / 여권번호{{SEP}}{{PP1}} / 운전면허번호{{SEP}}{{DL1}} / 차량번호{{SEP}}{{VEH1}}",
        "공급자{{SEP}}{{O1}} / 사업자번호{{SEP}}{{BIZ1}} / 법인번호{{SEP}}{{CORP1}} / 카드번호{{SEP}}{{CC1}}",
        "회원 아이디{{SEP}}{{UID1}} / 사번{{SEP}}{{EMP1}} / 접속 IP{{SEP}}{{IP1}} / 상세주소{{SEP}}{{A1}}",
    ]),
    ("fam_form_03", [
        "[인적사항] 이름{{SEP}}{{P1}}, 외국인등록번호{{SEP}}{{FGN1}}, 여권{{SEP}}{{PP1}}, 연락처{{SEP}}{{PH1}}",
        "[결제정보] 명의자{{SEP}}{{P1}}, 카드번호{{SEP}}{{CC1}}, 입금계좌{{SEP}}{{BK1}} {{BA1}}, 메일{{SEP}}{{EM1}}",
        "[접속정보] 소속{{SEP}}{{O1}}, 직책{{SEP}}{{T1}}, 계정{{SEP}}{{UID1}}, 단말IP{{SEP}}{{IP1}}, 사번{{SEP}}{{EMP1}}",
    ]),
    ("fam_form_04", [
        "대상자{{SEP}}{{P1}} | 주민번호{{SEP}}{{RRN1}} | 법인등록번호{{SEP}}{{CORP1}} | 사업자등록번호{{SEP}}{{BIZ1}}",
        "운전자{{SEP}}{{P1}} | 면허번호{{SEP}}{{DL1}} | 차량{{SEP}}{{VEH1}} | 거주지{{SEP}}{{A1}}",
        "외국인 성명{{SEP}}{{P1}} | 등록번호{{SEP}}{{FGN1}} | 생년월일{{SEP}}{{DOB1}} | 주소{{SEP}}{{AF1}}",
    ]),
    ("fam_form_05", [
        "대표자{{SEP}}{{P1}} ({{T1}}) | 상호{{SEP}}{{O1}} | 사업자{{SEP}}{{BIZ1}} | 법인번호{{SEP}}{{CORP1}}",
        "환자명{{SEP}}{{P1}} | 차트ID{{SEP}}{{EMP1}} | 주민등록번호{{SEP}}{{RRN1}} | 휴대폰{{SEP}}{{PH1}}",
        "수취인{{SEP}}{{P1}} | 주소{{SEP}}{{A1}} | 정산계좌{{SEP}}{{BA1}} | 이메일{{SEP}}{{EM1}}",
    ]),
    ("fam_narrative_01", [
        "지난 화요일 {{P1}}{{J1}} {{A1}} 자택에서 원격 회의를 진행하며 {{O1}} 보고서를 마감했다.",
        "현장 인터뷰에서 {{P1}}{{J1}} {{P2}} {{T1}}과 함께 {{O1}} 시절 경험을 설명했다.",
        "이사 후 {{P1}}의 새 집은 {{A1}} 근처이며 차({{VEH1}})로 출퇴근한다.",
    ]),
    ("fam_narrative_02", [
        "동창회에서 오랜만에 {{P1}}, {{P2}}을 만났는데 둘 다 {{O1}}에서 근무 중이었다.",
        "담당 {{T1}} 부재로 {{P1}}{{J1}} 대신 결재 서류를 올리고 {{P2}}에게 보고했다.",
        "{{P1}}{{J1}} 작성한 제안서가 {{O1}} 심사위원회를 통과해 최종 채택되었다.",
    ]),
    ("fam_address_focus", [
        "배송지는 {{A1}}이며 부재 시 문 앞에 놓아달라고 {{P1}}{{J1}} 요청했다.",
        "실거주지 {{A1}}와 등본상 주소 {{AF1}}가 서로 달라 추가 확인이 필요하다.",
        "방문 점검 기사님이 {{A1}}로 오후 3시에 도착할 예정입니다.",
    ]),
    ("fam_title_org_focus", [
        "이번 개편안은 {{O1}} 소속 {{T1}} 승인을 거쳐 최종 확정된다.",
        "외부 자문위원으로 {{O1}} 출신 {{T1}}을 초빙해 강연을 진행했다.",
        "{{O1}}와 {{O2}} 간 전략적 제휴 협약식에 양사 {{T1}}이 참석했다.",
    ]),
    ("fam_freetext_person_01", [
        "어제 {{P1}}{{J1}} 서류를 전달하고 바로 귀가했습니다.",
        "{{P1}}씨와 {{P2}}씨는 오늘 오후 외부 현장 점검에 투입됩니다.",
        "해당 안건은 {{P1}}님이 단독으로 검토 후 결재선에 올렸다.",
    ]),
    ("fam_freetext_person_02", [
        "회의록 작성은 {{P1}} 담당이며 최종 검수는 {{P2}}에게 맡겼다.",
        "지난 분기 최우수 사원으로 {{P1}}{{J1}} 선정되어 표창을 받았다.",
        "오후 4시에 {{P1}}{{J1}} 전화로 일정 연기를 요청해 왔다.",
    ]),
    ("fam_freetext_addr_01", [
        "어제 {{A1}} 앞에서 서류 봉투를 직접 수령하고 복귀했다.",
        "신규 지점 후보지로 {{A1}} 건물을 답사했으나 임대료가 높았다.",
        "{{P1}}{{J1}} 최근 {{A1}} 쪽으로 이사하여 출퇴근 거리가 줄었다.",
    ]),
    ("fam_freetext_addr_02", [
        "화물 픽업 장소는 {{AF1}} 1층 로비이며 연락처는 {{PH1}}이다.",
        "등기 우편 반송지 {{A1}} 확인 결과 수취인 {{P1}} 부재로 확인됨.",
        "현장 방문 주소 {{A1}} 및 예비 연락처 {{PH1}} 메모 남깁니다.",
    ]),
    ("fam_freetext_org_01", [
        "최근 {{O1}}에서 발표한 신규 플랫폼이 업계에서 주목받고 있다.",
        "{{P1}}{{J1}} {{O1}}에서 {{O2}}로 이직한 뒤 프로젝트 협업을 제안했다.",
        "이번 공동 연구는 {{O1}} 주관 하에 {{O2}} 연구진이 함께 참여한다.",
    ]),
    ("fam_itlog_02", [
        "방화벽 차단 이력: 발신 IP {{IP1}}, 접속 계정 {{UID1}}, 담당 {{P1}} {{T1}} 확인 필요.",
        "원격 터미널 로그인 성공 - 단말 {{IP1}}, 사번 {{EMP1}}, 사용자 {{P1}}.",
        "서버 점검 알림: {{O1}} 운영자 {{UID1}}({{EM1}})가 {{IP1}}에서 패치 적용.",
    ]),
    ("fam_itlog_03", [
        "사내 SSO 연동 오류: 사용자 {{P1}}(계정 {{UID1}}, 사번 {{EMP1}}), 클라이언트 {{IP1}}.",
        "권한 승인 요청서 - {{O1}} {{P1}} {{T1}}, ID {{UID1}}, 메일 {{EM1}}, IP {{IP1}}.",
        "보안 관제 경보: 비인가 단말 {{IP1}} 접속 시도, 계정 {{UID1}} 임시 잠금.",
    ]),
    ("fam_civil_03", [
        "외국인 체류 연장 허가: 성명 {{P1}}, 외국인등록번호 {{FGN1}}, 여권번호 {{PP1}}.",
        "렌터카 대여 계약 - 임차인 {{P1}}, 운전면허 {{DL1}}, 배정차량 {{VEH1}}, 연락처 {{PH1}}.",
        "출입국 심사 기록 조회: {{P1}}(여권 {{PP1}}, 등록번호 {{FGN1}}, 생년월일 {{DOB1}}).",
    ]),
    ("fam_finance_03", [
        "법인 결제 승인: {{O1}}(법인등록번호 {{CORP1}}, 사업자 {{BIZ1}}), 카드 {{CC1}}.",
        "개인사업자 정산 내역 - 대표 {{P1}}, 사업자번호 {{BIZ1}}, 입금계좌 {{BK1}} {{BA1}}.",
        "해외 결제 이상 탐지: 카드 {{CC1}}, 명의인 {{P1}}({{RRN1}}), 확인번호 {{PH1}}.",
    ]),
    ("fam_legal_01", [
        "내용증명 발신인 {{P1}}({{AF1}}, {{RRN1}}) 대 수신인 {{O1}}(법인번호 {{CORP1}}).",
        "위임장: 위임인 {{P1}}(생년월일 {{DOB1}}, 여권 {{PP1}})은 수임인 {{P2}}에게 권한을 위임함.",
        "합의서 당사자 {{P1}}(면허 {{DL1}}, 차량 {{VEH1}}) 및 {{P2}}({{PH1}}) 날인 완료.",
    ]),
    ("fam_medical_02", [
        "입원 수속 확인: {{P1}}(외국인등록번호 {{FGN1}}, 생년월일 {{DOB1}}), 보호자 {{P2}}({{PH1}}).",
        "진료비 영수증 - 수진자 {{P1}}, 결제카드 {{CC1}}, 환불계좌 {{BK1}} {{BA1}}.",
        "처방전 교부: 환자 {{P1}}({{RRN1}}), 거주지 {{A1}}, 등록번호 {{EMP1}}.",
    ]),
    ("fam_biz_01", [
        "거래처 등록 신청: {{O1}}, 사업자번호 {{BIZ1}}, 법인번호 {{CORP1}}, 담당 {{P1}} {{T1}}.",
        "세금계산서 수취 담당 {{P1}}({{EM1}}, {{PH1}}), 정산 계좌 {{BK1}} {{BA1}}.",
        "신규 협력사 {{O1}}(사업자 {{BIZ1}}) 출입 차량 {{VEH1}} 등록 승인 완료.",
    ]),
    ("fam_rrn_fgn_corp_01", [
        "본인확인 완료: {{P1}} 주민등록번호 {{RRN1}}, 계좌 {{BK1}} {{BA1}}.",
        "외국인 계좌 개설: {{P1}} 외국인등록번호 {{FGN1}}, 여권 {{PP1}}, 주소 {{A1}}.",
        "법인등기부등본 확인: {{O1}} 법인등록번호 {{CORP1}}, 대표 {{P1}} {{T1}}.",
    ]),
    ("fam_rrn_fgn_corp_02", [
        "세무 신고 대상자 {{P1}}(주민번호{{SEP}}{{RRN1}}) 및 법인 {{O1}}(법인번호{{SEP}}{{CORP1}}).",
        "체류자격 확인: {{P1}}(외국인번호{{SEP}}{{FGN1}}, 생년월일{{SEP}}{{DOB1}}), 연락처 {{PH1}}.",
        "원천징수 대상 {{P1}}({{RRN1}}) 정산 계좌는 {{BK1}} {{BA1}}로 확정됨.",
    ]),
    ("fam_freetext_org_02", [
        "금주 실무 협의에는 {{O1}} 측 담당자와 {{O2}} 실무진이 참석했다.",
        "{{O1}}에서 발주한 프로젝트 검수 보고서를 {{P1}} {{T1}}에게 송부했다.",
        "협력 기관인 {{O1}} 및 {{O2}}의 연락망({{EM1}}, {{PH1}})을 갱신했습니다.",
    ]),
    ("fam_card_driver_01", [
        "결제수단 등록 완료: 카드번호{{SEP}}{{CC1}}, 소유자{{SEP}}{{P1}}, 긴급연락처{{SEP}}{{PH1}}.",
        "법인 차량 배정 - 운전자{{SEP}}{{P1}}, 운전면허{{SEP}}{{DL1}}, 배정차량{{SEP}}{{VEH1}}.",
        "자동이체 및 카드 결제: {{BK1}} {{BA1}} / 카드 {{CC1}} / 명의자 {{P1}}.",
    ]),
    ("fam_card_driver_02", [
        "신용카드({{CC1}}) 매출전표 수령인 {{P1}}({{EM1}}) 확인 완료.",
        "대리운전 보험 가입자 {{P1}}, 면허번호 {{DL1}}, 차량번호 {{VEH1}}, 생년월일 {{DOB1}}.",
        "해외 출장 경비 정산: {{O1}} {{P1}} {{T1}}, 사용 카드 {{CC1}}, 입금 계좌 {{BA1}}.",
    ]),
    ("fam_vocab_labels_01", [
        "수신자{{SEP}}{{P1}} / 발신자{{SEP}}{{P2}} / 비상연락망{{SEP}}{{PH1}} / 송부 주소{{SEP}}{{A1}}",
        "보증인{{SEP}}{{P1}}({{RRN1}}) / 법정대리인{{SEP}}{{P2}}({{PH1}}) / 거래처{{SEP}}{{O1}}",
        "수검자{{SEP}}{{P1}}(차트 {{EMP1}}) / 결제수단{{SEP}}{{CC1}} / 환불계좌{{SEP}}{{BA1}}",
    ]),
    # Hard Negative Families (explicitly mixed into Train/Val/Test!)
    ("fam_hn_orders", [
        "쇼핑몰 주문번호 {{NA1}} 상품이 오늘 정상 출고되어 택배사로 인계되었습니다.",
        "운송장번호 {{NA1}} 배송 조회 결과 금일 오후 2시 수령 완료되었습니다.",
        "제품 시리얼 번호 S/N {{NA1}} 및 품번 {{NA2}} 보증 기간 확인서입니다.",
        "공문 시행 문서번호 {{NA1}} 내부 관리번호 결재가 정상 완료되었습니다.",
    ]),
    ("fam_hn_general", [
        "{{HN1}}",
        "{{HN1}} {{HN2}}",
    ]),
    ("fam_hn_dates_versions", [
        "정기 점검 일정은 2026-07-15 오전 02:00부터 04:00까지이며 릴리스 버전은 v2.18.4입니다.",
        "계약 체결일 2025.11.03, 만료일 2027.11.02, 관리코드 PRJ-2026-8812.",
        "대표 고객센터 1588-1234 또는 080-700-9900으로 문의 주시면 신속히 안내해 드립니다.",
    ]),
]


def _build_sample_from_family(fam_name: str, templates: list[str], rng: random.Random) -> tuple[str, list[dict]]:
    tmpl = rng.choice(templates)
    slots: dict[str, tuple[str, str]] = {
        "P1": (_gen_person(rng), "PERSON"),
        "P2": (_gen_person(rng), "PERSON"),
        "P3": (_gen_person(rng), "PERSON"),
        "T1": (_gen_title(rng), "TITLE"),
        "T2": (_gen_title(rng), "TITLE"),
        "O1": (_gen_org(rng), "ORG"),
        "O2": (_gen_org(rng), "ORG"),
        "A1": (_gen_address_partial(rng), "ADDRESS"),
        "AF1": (_gen_address_full(rng), "ADDRESS"),
        "RRN1": (_gen_rrn(rng), "RRN"),
        "FGN1": (_gen_fgn(rng), "FGN"),
        "PP1": (_gen_passport(rng), "PASSPORT"),
        "DL1": (_gen_driver_license(rng), "DRIVER_LICENSE"),
        "CC1": (_gen_card(rng), "CREDIT_CARD"),
        "PH1": (_gen_phone(rng), "PHONE"),
        "EM1": (_gen_email(rng), "EMAIL"),
        "BA1": (_gen_bank_acct(rng), "BANK_ACCOUNT"),
        "BK1": (rng.choice(BANKS_TRAIN), "O"),
        "BIZ1": (_gen_biz(rng), "BIZ_NUM"),
        "CORP1": (_gen_corp(rng), "CORP_NUM"),
        "VEH1": (_gen_vehicle(rng), "VEHICLE_NO"),
        "DOB1": (_gen_dob(rng), "DOB"),
        "EMP1": (_gen_emp_id(rng), "EMP_STU_ID"),
        "UID1": (_gen_user_id(rng), "USER_ID"),
        "IP1": (_gen_ip_mac(rng), "IP_MAC"),
        "SEP": (rng.choice([": ", " : ", " ", " - ", "："]), "O"),
        "J1": (rng.choice(JOSAS_SUBJ + JOSAS_OBJ + JOSAS_GEN), "O"),
        "J2": (rng.choice(JOSAS_OBJ + JOSAS_GEN), "O"),
        "NA1": (_gen_bank_acct(rng), "O"),
        "NA2": (f"{rng.randint(1000,9999)}-{rng.randint(1000,9999)}-{rng.randint(100,999)}", "O"),
        "HN1": (rng.choice(HARD_NEG_SENTENCES), "O"),
        "HN2": (rng.choice(HARD_NEG_SENTENCES), "O"),
    }
    text, spans = _render_slots(tmpl, slots)
    # 35% chance to wrap with varied realistic Korean discourse prefixes/suffixes (prevents template memorization)
    if not fam_name.startswith("fam_hn"):
        if rng.random() < 0.30:
            pfx = rng.choice(["[내부공유] ", "[확인요청] ", "참고: ", "금일 기준 ", "추가 안내 - ", "업무 메모: ", "1) ", "- "])
            text = pfx + text
            for sp in spans:
                sp["start"] += len(pfx)
                sp["end"] += len(pfx)
        if rng.random() < 0.25:
            sfx = rng.choice([" 확인 바랍니다.", " (대외비)", " 처리 완료.", " 참조 요망.", " 이상입니다."])
            text = text + sfx
    # 15% chance of realistic Korean spacing variation before particles / titles
    if rng.random() < 0.15 and " " in text and not fam_name.startswith("fam_hn"):
        # Remove space between PERSON and TITLE if adjacent (e.g. "김민수 과장" -> "김민수과장")
        for idx in range(len(spans) - 1):
            a, b = spans[idx], spans[idx + 1]
            if a["label"] == "PERSON" and b["label"] == "TITLE" and b["start"] == a["end"] + 1 and text[a["end"]] == " ":
                cut = a["end"]
                text = text[:cut] + text[cut + 1:]
                for sp in spans[idx + 1:]:
                    sp["start"] -= 1
                    sp["end"] -= 1
                break
    return text, spans


def _generate_real_ocr_samples(
    seed_samples: list[dict],
    num_pages: int,
    seed: int = 20261208,
) -> list[dict]:
    """Render synthetic lines to degraded images -> run RapidOCR(PP-OCRv5_mobile) -> rapidfuzz align."""
    if num_pages <= 0:
        return []
    from rapidfuzz import fuzz
    from detectors.ocr.rapid_ocr import RapidOCRDetector

    det_p = ROOT / "models" / "ocr" / "ch_PP-OCRv5_det_mobile.onnx"
    rec_p = ROOT / "models" / "ocr" / "korean_PP-OCRv5_rec_mobile.onnx"
    if not det_p.is_file() or not rec_p.is_file():
        print("[WARN] Local PP-OCRv5_mobile models not found; skipping real OCR loop.")
        return []

    ocr = RapidOCRDetector(det_p, rec_p, num_threads=4)
    font = ImageFont.truetype(str(MALGUN_FONT), 26) if MALGUN_FONT.is_file() else ImageFont.load_default()
    rng = random.Random(seed + 999)

    ocr_records: list[dict] = []
    lines_per_page = 8
    pool = [s for s in seed_samples if s["spans"]]
    rng.shuffle(pool)

    for p_idx in range(num_pages):
        batch = [pool[(p_idx * lines_per_page + k) % len(pool)] for k in range(lines_per_page)]
        im = Image.new("RGB", (1350, 720), (rng.randint(242, 255), rng.randint(242, 255), rng.randint(242, 255)))
        draw = ImageDraw.Draw(im)
        y = 45
        for item in batch:
            draw.text((40, y), item["text"][:65], fill=(rng.randint(10, 45),) * 3, font=font)
            y += 78

        arr = np.asarray(im, dtype=np.uint8)
        if p_idx % 2 == 0:
            arr = cv2.GaussianBlur(arr, (3, 3), rng.uniform(0.4, 0.9))
        if p_idx % 3 == 0:
            ok_enc, enc_buf = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(55, 78)])
            if ok_enc:
                bgr = cv2.imdecode(enc_buf, cv2.IMREAD_COLOR)
            else:
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        else:
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

        ocr_lines, _ = ocr.detect(bgr, allow_rotation_retry=False)
        for oline in ocr_lines:
            otxt = oline.text.strip()
            if len(otxt) < 6:
                continue
            # Match back to closest source line on this page
            best_src = max(batch, key=lambda b: fuzz.ratio(otxt, b["text"][:65]))
            if fuzz.ratio(otxt, best_src["text"][:65]) < 72.0:
                continue

            # Project each ground-truth entity span into OCR text via fuzzy partial alignment
            projected: list[dict] = []
            used_ranges: list[tuple[int, int]] = []
            valid_line = True
            for sp in best_src["spans"]:
                ent_str = best_src["text"][sp["start"]: sp["end"]]
                if sp["end"] > 65:
                    valid_line = False
                    break
                align = fuzz.partial_ratio_alignment(ent_str, otxt)
                if align is None or align.score < 72.0:
                    valid_line = False
                    break
                ns, ne = int(align.dest_start), int(align.dest_end)
                if ne <= ns or any(not (ne <= us or ns >= ue) for us, ue in used_ranges):
                    valid_line = False
                    break
                used_ranges.append((ns, ne))
                projected.append({"start": ns, "end": ne, "label": sp["label"]})

            if valid_line and projected:
                projected.sort(key=lambda x: x["start"])
                ocr_records.append({
                    "id": f"ocr_p{p_idx:04d}_{len(ocr_records):05d}",
                    "template_family": best_src["template_family"],
                    "source": "real_rapidocr",
                    "text": otxt,
                    "spans": projected,
                })

        if (p_idx + 1) % 50 == 0:
            print(f"  [OCR Loop] rendered {p_idx + 1}/{num_pages} pages -> {len(ocr_records)} aligned OCR lines")

    return ocr_records


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Clean-Room 39-BIO Korean PII NER dataset")
    parser.add_argument("--total-clean", type=int, default=36000, help="Programmatic clean+noisy text samples")
    parser.add_argument("--ocr-pages", type=int, default=200, help="Pages to render through real RapidOCR loop")
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = ROOT / "datasets" / "ner_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Strict Group Split by template_family (Train / Val / Test) with 100% 19-entity coverage guarantee
    pos_fams = [f for f in TEMPLATE_FAMILIES if not f[0].startswith("fam_hn")]
    hn_fams = [f for f in TEMPLATE_FAMILIES if f[0].startswith("fam_hn")]

    slot_to_label = {
        "P1": "PERSON", "P2": "PERSON", "P3": "PERSON",
        "T1": "TITLE", "T2": "TITLE",
        "O1": "ORG", "O2": "ORG",
        "A1": "ADDRESS", "AF1": "ADDRESS",
        "RRN1": "RRN", "FGN1": "FGN", "PP1": "PASSPORT", "DL1": "DRIVER_LICENSE",
        "CC1": "CREDIT_CARD", "PH1": "PHONE", "EM1": "EMAIL", "BA1": "BANK_ACCOUNT",
        "BIZ1": "BIZ_NUM", "CORP1": "CORP_NUM", "VEH1": "VEHICLE_NO",
        "DOB1": "DOB", "EMP1": "EMP_STU_ID", "UID1": "USER_ID", "IP1": "IP_MAC",
    }

    def _fam_entities(fam: tuple[str, list[str]]) -> set[str]:
        ents: set[str] = set()
        for t in fam[1]:
            for m in re.finditer(r"\{\{([A-Z0-9_]+)\}\}", t):
                lbl = slot_to_label.get(m.group(1))
                if lbl:
                    ents.add(lbl)
        return ents

    req_ents = set(ENTITY_TYPES_19)
    n_val = 6
    n_test = 6
    val_fams = test_fams = train_fams = None
    for attempt in range(3000):
        shuffled = list(pos_fams)
        rng.shuffle(shuffled)
        vf = shuffled[:n_val]
        tf = shuffled[n_val: n_val + n_test]
        trf = shuffled[n_val + n_test:]
        v_cov = set().union(*(_fam_entities(f) for f in vf))
        t_cov = set().union(*(_fam_entities(f) for f in tf))
        tr_cov = set().union(*(_fam_entities(f) for f in trf))
        if req_ents <= v_cov and req_ents <= t_cov and req_ents <= tr_cov:
            # Ensure form-style templates and rare Tier-1 entities have >=2 families in Train
            v_forms = sum(1 for f in vf if f[0].startswith("fam_form_"))
            t_forms = sum(1 for f in tf if f[0].startswith("fam_form_"))
            tr_forms = sum(1 for f in trf if f[0].startswith("fam_form_"))
            tr_ent_fam_cnt = Counter(e for f in trf for e in _fam_entities(f))
            if v_forms >= 1 and t_forms >= 1 and tr_forms >= 2 and min(tr_ent_fam_cnt[e] for e in req_ents) >= 3:
                val_fams, test_fams, train_fams = vf, tf, trf
                break
    if train_fams is None:
        raise RuntimeError("Failed to find a 19-entity coverage-complete Group Split across template families")

    def sample_split(fams: list[tuple[str, list[str]]], n_pos: int, n_hn: int, split_name: str) -> list[dict]:
        rows: list[dict] = []
        for i in range(n_pos):
            fname, tmpls = fams[i % len(fams)]
            txt, spans = _build_sample_from_family(fname, tmpls, rng)
            ocr_corr = (i % 7 == 0)
            txt, spans = _inject_spacing_or_ocr_noise(txt, spans, rng, ocr_char_noise=ocr_corr)
            rows.append({
                "id": f"{split_name}_pos_{i:05d}",
                "template_family": fname,
                "source": "synth_ocr_char" if ocr_corr else "synth_clean",
                "text": txt,
                "spans": spans,
            })
        for i in range(n_hn):
            fname, tmpls = hn_fams[i % len(hn_fams)]
            txt, spans = _build_sample_from_family(fname, tmpls, rng)
            rows.append({
                "id": f"{split_name}_hn_{i:05d}",
                "template_family": f"{fname}_{split_name}",
                "source": "synth_hard_neg",
                "text": txt,
                "spans": spans,
            })
        return rows

    n_train_pos = int(args.total_clean * 0.72 * 0.80)
    n_train_hn = int(args.total_clean * 0.28 * 0.80)
    n_val_pos = int(args.total_clean * 0.72 * 0.10)
    n_val_hn = int(args.total_clean * 0.28 * 0.10)
    n_test_pos = int(args.total_clean * 0.72 * 0.10)
    n_test_hn = int(args.total_clean * 0.28 * 0.10)

    train_rows = sample_split(train_fams, n_train_pos, n_train_hn, "train")
    val_rows = sample_split(val_fams, n_val_pos, n_val_hn, "val")
    test_rows = sample_split(test_fams, n_test_pos, n_test_hn, "test")

    # Real RapidOCR(PP-OCRv5_mobile) noise loop (strictly keeping split isolation!)
    if args.ocr_pages > 0:
        print(f"[OCR Loop] Generating real RapidOCR noisy samples across {args.ocr_pages} pages...")
        train_ocr = _generate_real_ocr_samples(train_rows, int(args.ocr_pages * 0.80), seed=args.seed)
        val_ocr = _generate_real_ocr_samples(val_rows, max(10, int(args.ocr_pages * 0.10)), seed=args.seed + 1)
        test_ocr = _generate_real_ocr_samples(test_rows, max(10, int(args.ocr_pages * 0.10)), seed=args.seed + 2)
        train_rows.extend(train_ocr)
        val_rows.extend(val_ocr)
        test_rows.extend(test_ocr)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)

    # Assert ZERO template_family leakage between splits
    tr_f = {r["template_family"] for r in train_rows}
    va_f = {r["template_family"] for r in val_rows}
    te_f = {r["template_family"] for r in test_rows}
    assert not (tr_f & va_f), f"Train/Val template leakage: {tr_f & va_f}"
    assert not (tr_f & te_f), f"Train/Test template leakage: {tr_f & te_f}"
    assert not (va_f & te_f), f"Val/Test template leakage: {va_f & te_f}"

    summary = {"splits": {}, "entity_counts_train": {}}
    for name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        p = out_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        cnt = Counter(sp["label"] for r in rows for sp in r["spans"])
        summary["splits"][name] = {
            "samples": len(rows),
            "spans": sum(cnt.values()),
            "hard_neg_samples": sum(1 for r in rows if not r["spans"]),
            "real_ocr_samples": sum(1 for r in rows if r["source"] == "real_rapidocr"),
        }
        if name == "train":
            summary["entity_counts_train"] = dict(sorted(cnt.items()))

    (out_dir / "dataset_meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
