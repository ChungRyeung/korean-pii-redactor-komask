# 로컬 CPU 전용 AI 개인정보(PII) 마스킹 시스템 설계 명세서 (v1.2)

* **문서 버전**: v1.2 *(Rev.2: Python 3.12 · 안 A 수직 슬라이스 · 네이티브 베이스라인 · 모델/튜닝 다이어트 · P0/P1 사전 감사 반영 확정본)*
* **표준 런타임**: **Python 3.12** (Windows 64-bit, `venv_train` / `venv_deploy` 동일 메이저·마이너 버전 통일)
* **개발·학습 환경**: AMD Ryzen 7 7700 / NVIDIA RTX 4070 Super (12GB VRAM) / 64GB RAM
* **배포 목표 환경**: 일반 가정용·사무용 PC (4~6코어 AVX2+ CPU, 8~16GB RAM, **AI·OCR·CV 연산 GPU 미사용 100% 오프라인**)
* **구현 착수 전략**: **안 A** — Phase 0(기반·보안·라이선스 가드레일) $\to$ Phase 1(**파인튜닝 0건 네이티브 베이스라인** E2E 수직 슬라이스 및 정량 실측) $\to$ 실측 데이터 기반 Phase 2(최소 모델 학습·단일화 결정)
* **라이선스 정책**: **AGPL / 비예외 GPL / CC BY-SA / NC(비상업) 종속성 0건** (전체 코드·모델·학습 파이프라인 상용·비공개 재배포 가능)

---

## 1. 프로젝트 목적 및 v1.2 범위 정의

### 1.1 개발 목적
외부 클라우드나 API로 파일을 전송하지 않고, GPU가 없는 일반 가정용 PC의 CPU만으로 문서와 사진 속 개인정보(PII) 및 민감정보를 **정확하게 탐지하고 비가역적으로 제거**하는 완전 오프라인 로컬 데스크톱 애플리케이션을 구축한다.

1. **원천 보안 보장**: 파일 파싱, AI 추론, 마스킹, 검증 전 과정을 오프라인 로컬에서 실행하며 AI·OCR·CV 연산 경로에서 GPU 가속을 원천 차단한다.
2. **한국어 특화 고정밀 탐지**: 한국어 조사 결합, OCR 오독 노이즈, 비정형 서술형 민감정보를 **규칙 기반 필터 + 경량 한국어 NER + 의미론적 유사도 검증**의 3계층 구조로 해결한다.
3. **비대칭 학습·배포 분리**: 데이터 생성, 파인튜닝, 지식 증류, 양자화는 보유한 RTX 4070 Super 환경에서 완료하고, 배포판은 PyTorch와 CUDA 의존성을 완전히 제거한 경량 순수 CPU ONNX 앱으로 패키징한다.
4. **상용·개수 배포 자유도 확보**: 베이스 모델 파인튜닝, 양자화, 앱 패키징 및 폐쇄형 상용 배포 시 소스 공개 의무나 동일조건변경허락(SA) 제약이 발생하지 않도록 Permissive 계열 스택과 청정 합성 데이터셋만 채택한다.
5. **비정상 상황 통제 및 Fail-Closed 보장**: 발견된 개인정보의 비가역적 제거를 보장하고, AI 판단 오류·미지원 구조·프로세스 강제 종료 상황에서도 미검증 파일이나 임시 평문 데이터가 유출되지 않도록 통제한다.

### 1.2 v1.2 동결 범위 (Scope Freeze)

| 구분 | v1.2 정식 지원 범위 (In-Scope) | 후속 버전 분리 (Out-of-Scope / Phase 6+) |
| :--- | :--- | :--- |
| **지원 문서** | `PDF` (하이브리드 일반 보안 / 최고 보안 전페이지 래스터 모드), `DOCX`, `HWPX`, `XLSX` (Phase 3 후반) | 구형 바이너리 `HWP` (v1에서는 명시적 미지원 차단 및 PDF/HWPX 변환 안내) |
| **지원 이미지** | `JPG`, `PNG`, `TIFF` (멀티페이지 포함), 문서 내 삽입 이미지 재귀 처리 | 동영상(`MP4` 등), 음성 파일(`WAV`, `MP3`) |
| **탐지 엔진** | 규칙 기반 필터 + `KoELECTRA` 양자화 NER + `E5` 앵커 유사도*(Phase 1 실측 후 `KoELECTRA` Multi-Task 단일 통합 가능)* + `RapidOCR` + `YuNet` + `D-FINE-N`(Apache-2.0) 커스텀 시각 모델 + `zxing-cpp` QR/바코드 | 로컬 소형 LLM(`Qwen2.5-3B` 등 Apache-2.0 계열) 경계 구간 판별기 (기본 배포판 제외, 선택 플러그인) |
| **출력 정책** | 비가역 단색 블랙 마스킹, 무손실 기본 출력, 메타데이터·숨김 레이어 소거, 원본 보존(덮어쓰기 금지) | SSD 물리 섹터 완전 삭제(Wiping), 가명처리 복원 키 관리 서버 |

---

## 2. PII 분류 체계 및 통합 의사결정 정책

### 2.1 개인정보·민감정보 분류 체계 (텍스트 19종 / 서술형 6종 / 시각 6종)

텍스트 BIO 태깅 대상(19종, `O` 포함 **39개 BIO 라벨**), 서술형 민감정보 탐색 대상(6종), 시각 객체 탐지 대상(6종)을 명확히 일치시켜 관리한다.

| 위험 등급 | 분류 | 세부 유형 코드 (Entity Type) | 주요 탐지 수단 | 의미론적 유사도 기각 가능 여부 |
| :--- | :--- | :--- | :--- | :--- |
| **Tier-1 (고위험 확정, 5종)** | 고유식별·금융 | `RRN`(주민등록번호), `FGN`(외국인등록번호), `PASSPORT`(여권번호), `DRIVER_LICENSE`(운전면허번호), `CREDIT_CARD`(카드번호) | 정규식 + 체크섬(신뢰도 가점/보조) + NER | **절대 불가 (강제 마스킹 또는 OCR 오류 시 검수 보류)** |
| **Tier-2 (문맥 의존, 14종)** | 연락·신원·조직·식별 | `PERSON`(이름), `PHONE`(전화번호), `EMAIL`(이메일), `ADDRESS`(상세주소), `BANK_ACCOUNT`(계좌번호), `BIZ_NUM`(사업자등록번호), `CORP_NUM`(법인등록번호), `VEHICLE_NO`(차량번호), `DOB`(생년월일), `ORG`(소속), `TITLE`(직함), `EMP_STU_ID`(사번/학번), `USER_ID`(계정 ID), `IP_MAC`(IPv4·IPv6·MAC 주소) | 정규식 + 사전 + NER + **트랙 A 유사도 보정** | **조건부 제한** (고신뢰 부정 문맥 및 허용 조건 충족 시에만 해제, 불확실 시 검수 큐) |
| **Tier-3 (서술형 민감, 6종)** | 비정형 민감문장 | `SENSITIVE_HEALTH`(질병·진단), `SENSITIVE_FINANCE`(채무·신용), `SENSITIVE_HR`(인사징계), `SENSITIVE_BELIEF`(정치·종교·노조), `SENSITIVE_LEGAL`(범죄·소송), `SENSITIVE_PHYSICAL`(특이 신체 특징) | **트랙 B 임베딩 프로토타입 탐색** | 해당 없음 (문장 단위 추가 탐지 및 검수 플래그) |
| **Visual (시각 PII, 6종)** | 비문자·코드 객체 | `FACE`(얼굴), `LICENSE_PLATE`(차량번호판), `ID_CARD`(신분증), `STAMP`(도장), `SIGNATURE`(서명), `QR_BARCODE`(QR코드·바코드) | `YuNet` + `D-FINE-N` + `zxing-cpp` | 해당 없음 (신뢰도 임계치 기반 마스킹/검수) |

> **유형별 세부 정책**
> * **부분 마스킹 번호 처리**: 이미 뒷자리가 `*` 등으로 가려진 부분 마스킹 번호는 정책 설정(`redact_partial_masked`, 기본값 `True`)에 따라 마스킹하거나 `REVIEW`로 분류한다.
> * **QR코드·바코드 처리**: 이미지·문서 내 QR코드/바코드가 탐지되면 디코딩 텍스트를 NLP 파이프라인으로 전달해 PII 포함 시 마스킹하며, 디코딩에 실패하거나 `redact_all_barcodes=True`인 경우 보수적으로 마스킹 또는 `REVIEW` 처리한다.
> * **도장(`STAMP`)과 서명(`SIGNATURE`) 분리**: 시각 특징(인주 색상·기하 형태 vs 흑백 필기체)이 달라 단일 클래스로 합치지 않고 별도 클래스로 학습·평가한다.
> * **유명인·조직·직함 정책 분리**: 기본 모드에서는 공적 인물 이름을 자동 제외하지 않는다(동명이인 누락 방지). `ORG`와 `TITLE`은 정책 프로필(엄격: 즉시 마스킹 / 표준: `PERSON` 인접 시 마스킹, 단독 출현 시 `REVIEW`)로 제어한다.
> * **시각 모델 기능 정직성**: 검증된 가중치가 로드된 클래스만 UI에서 지원 기능으로 활성화한다.

### 2.2 완전 정의된 통합 의사결정 상태 머신 (빈 구간 및 예외 제거)

의미론적 유사도(트랙 A)는 후보 스팬을 `[ENTITY]`로 치환한 앞뒤 40~60자 문맥을 임베딩해 긍정 앵커($A_k^+$) 및 부정 앵커($A_k^-$)와의 최대 코사인 유사도를 계산한다.

$$
S_{\text{pos}} = \max_{\mathbf{a} \in A_k^+} (\mathbf{v}(c) \cdot \mathbf{a}), \qquad S_{\text{neg}} = \max_{\mathbf{b} \in A_k^-} (\mathbf{v}(c) \cdot \mathbf{b}), \qquad \Delta S = S_{\text{pos}} - S_{\text{neg}}
$$

모든 임계값($\tau_{\text{pos}, k}$, $\tau_{\text{neg}, k}$, 마진 $m_k$, 트랙 B 임계값 $\tau_{\text{trackB}}$)은 코드에 하드코딩하지 않고 `configs/thresholds.yaml`로 관리한다. **초기 네이티브 베이스라인 및 1차 튜닝 단계에서는 14개 유형별 48개 파라미터를 개별 조정하지 않고 전역·그룹별 임계값(2~6개, 예: 기본 $m = 0.06$, $\tau_{\text{trackB}} = 0.78$)으로 단순화해 시작**하며, 실측 평가에서 오탐·누락이 집중되는 유형에 한해 선택 세분화한다.

판정 로직은 어떠한 입력(`NaN`, 양쪽 고점수, 임계값 미달 등)에서도 미정의 구간이 발생하지 않도록 아래 **우선순위 결정 트리**로 완전 정의한다. 또한 Phase 2에서 **경로 1(`KoELECTRA` Multi-Task 통합, `E5` 제거)** vs **경로 2·3(`E5` 유지)** 분기 시 정책 엔진을 재작성하지 않도록 판정 입력을 공통 **`ContextEvidence`**로 추상화하며, `TIER_1` 후보(`is_ocr_fallback_only=True` 포함)는 정책 불변식(`eligible_for_ignore=False`)을 강제해 5순위(`IGNORE`)로 절대 분기하지 않도록 보장한다.

```python
import math
from dataclasses import dataclass
from typing import Literal, Optional

@dataclass(frozen=True)
class ContextEvidence:
    pos_score: Optional[float] = None
    neg_score: Optional[float] = None
    mode: Literal["DUAL_ANCHOR", "CLASSIFIER", "NONE"] = "NONE"

def _is_invalid_num(val: Optional[float]) -> bool:
    return val is not None and (math.isnan(val) or math.isinf(val))

def decide_candidate(cand, ev: ContextEvidence, cfg, mode: str) -> str:
    # 1순위: 수치 오류 또는 추론 예외 -> 파일 단위 Fail-Closed 차단
    if cand.inference_error or _is_invalid_num(ev.pos_score) or _is_invalid_num(ev.neg_score):
        return "BLOCK"

    # 2순위: Tier-1 고위험 확정 패턴 또는 고신뢰 확정 규칙 -> 문맥 기각 절대 불가
    if cand.risk_tier == "TIER_1" and not cand.is_ocr_fallback_only:
        return "REDACT"
    if cand.hard_positive:
        return "REDACT"

    # 문맥 근거 미제공(NONE) 시 보수적 분기
    if ev.mode == "NONE" or ev.pos_score is None:
        return "REDACT" if mode == "STRICT" else "REVIEW"

    # DUAL_ANCHOR(E5: s_pos, s_neg) / CLASSIFIER(Multi-Task: p_pii, 1 - p_pii) 공통 정규화
    s_pos = ev.pos_score
    s_neg = ev.neg_score if ev.neg_score is not None else (1.0 - s_pos)
    delta_s = s_pos - s_neg
    pos_pass = s_pos >= cfg.get_tau_pos(cand.entity_type, ev.mode)
    neg_pass = s_neg >= cfg.get_tau_neg(cand.entity_type, ev.mode)
    margin = cfg.get_margin(cand.entity_type, ev.mode)

    # 3순위: 문맥 혼재 (긍정·부정 모두 임계치 이상, 또는 긍정·부정 키워드 공존)
    if (pos_pass and neg_pass) or cand.has_conflicting_keywords:
        return "REDACT" if mode == "STRICT" else "REVIEW"

    # 4순위: 긍정 문맥 우세
    if pos_pass and delta_s > margin:
        return "REDACT"

    # 5순위: 부정 문맥 우세 + 해제 자격 충족 (Tier-2 저신뢰 후보에 한정, Tier-1 절대 기각 불가)
    if cand.risk_tier != "TIER_1" and neg_pass and delta_s < -margin and cand.eligible_for_ignore:
        return "IGNORE"

    # 6순위: 그 외 모든 미달·경계·불확실 구간 (Dead Zone 원천 차단)
    return "REDACT" if mode == "STRICT" else "REVIEW"
```

* **스팬 충돌 및 병합 정책**: 동일 위치 또는 겹치는 오프셋에 복수 후보가 탐지된 경우, ① `TIER_1`이 `TIER_2`보다 우선하며(단, 후보 직전 15자 이내 최인접 라벨이 `법인` 키워드인 13자리 번호는 `CORP_NUM`으로 우선 매칭해 `RRN` 오분류를 방지하되, 직전에 `주민` 라벨이 더 가까우면 `RRN` 유지), ② 동일 등급 내에서는 더 긴 포괄 스팬(또는 합집합 병합)을 채택하고, ③ `TIER_2` 내부 정형 패턴 경합 시 `PHONE / BIZ_NUM / CORP_NUM / VEHICLE_NO > BANK_ACCOUNT(구분자형) > BANK_ACCOUNT(무구분자형)` 순서를 적용하며, ④ 탐지기 경합 시 `REGEX+CHECKSUM > NER > DICTIONARY` 순으로 대표 유형을 지정하되 병합된 모든 탐지 출처(`detectors`)를 보존한다.
* **트랙 B (서술형 민감정보)**: 기존 후보와 독립적으로 전체 문단(1~2문장 슬라이딩 청크)을 탐색해 $\tau_{\text{trackB}}$ 초과 문장을 `REDACT`(엄격 모드) 또는 `REVIEW`(표준 모드) 대상으로 추가한다.

---

## 3. 시스템 아키텍처, 실행 모드 및 공통 데이터 모델

### 3.1 멀티프로세스 Worker 격리 및 작업 상태 머신

ONNX Runtime 메모리 아레나와 OS 힙 할당자의 메모리 미반환 문제를 근본 해결하고 손상 파일 크래시를 격리하기 위해, 실행 단계를 독립 프로세스로 분리하고 **작업 상태 머신**으로 제어한다.

* **작업 상태 전이**: `QUEUED` $\to$ `PRECHECK` $\to$ `PARSING_VISION` $\to$ `DETECTING_NLP` $\to$ `REDACTING` $\to$ `VALIDATING` $\to$ (`COMPLETED` | `REVIEW_REQUIRED` | `QUARANTINED` | `FAILED`)
* **표준 모드 vs 저메모리 모드 동작 차이**:

| 구분 | 표준 모드 (권장 RAM 16GB+) | 저메모리 모드 (8GB RAM PC용) |
| :--- | :--- | :--- |
| **Worker 수명주기** | 배치 동안 Vision Worker와 NLP Worker를 풀로 유지(재로딩 지연 최소화) | **파일(또는 소배치) 완료 시마다 Pass 1 Worker 완전 종료 후 Pass 2 Worker 기동** (OS 100% RAM 회수) |
| **동시성 ($W \times T$)** | 물리 코어의 절반 범위 내 파이프라인 병렬 처리 | 순차 단일 실행 (`intra_op_num_threads` 최대 2~4 제한) |
| **임시 IR 전달** | 소켓 비의존 전용 파이프 IPC (상속 익명 파이프 / Win32 Named Pipe + `SharedMemory`) | 인메모리 IPC 우선, 임계치($50\text{ MB}$) 초과 시 세션키 암호화 임시 저장 |
| **목표 피크 RAM** | $2.0\text{ GB}$ 이하 (최적화 목표 $1.1\text{ GB}$) | $1.0\text{ GB}$ 이하 (최적화 목표 $700\text{ MB}$) |

* **Windows 실장 Worker·IPC 격리 규약**:
  1. **명시적 서브프로세스 기동**: Windows + PyInstaller(`--onedir`) 환경의 `multiprocessing` `spawn` 오버헤드 및 내부 루프백 소켓(`socketpair`) 충돌을 제거하기 위해 `subprocess.Popen([exe, "--worker", "vision|nlp"])` 방식으로 기동하고, 자식 프로세스 실행 직전 CPU-Only·스레드 환경변수를 선주입한다.
  2. **소켓 비의존 전용 파이프 IPC (`stdin`/`stdout` 제어 채널 금지)**: `onnxruntime`, `OpenCV`, `PDFium`, `qpdf` 등 네이티브 C/C++ DLL은 Python `sys.stdout`을 우회해 OS FD 1번(`stdout`)으로 초기화 경고·오류를 직접 출력할 수 있어 길이-프리픽스 바이너리 프레임을 파손시킨다. 따라서 **`stdout`/`stderr`는 PII가 제거된 진단 로그 전용으로 분리**하고, 제어 채널은 **상속형 익명 파이프 핸들(`CreatePipe` + 핸들 인자 전달, 전역 네임스페이스 미노출 우선 권장)** 또는 **보안 강화 Win32 Named Pipe(`\\.\pipe\LocalPII_<csprng_token>`, `PIPE_REJECT_REMOTE_CLIENTS`, `nMaxInstances=1`, 현재 사용자 SID DACL)**만 사용한다. 대용량 버퍼는 `SharedMemory`로 전달해 소켓 가드와 충돌하지 않도록 보장한다.
  3. **커널 수준 수명·리소스 강제**: 모든 Worker를 **Windows Job Object**(`JOB_OBJECT_LIMIT_PROCESS_MEMORY`, `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)에 묶어 Orchestrator 강제 종료·OOM·타임아웃 시 OS 커널이 자식 프로세스를 즉시 회수한다.

### 3.2 강제 종료 대비 임시 데이터 보호 정책

프로세스 강제 종료(`SIGKILL`/작업 관리자 종료)·크래시·정전 시 `finally` 블록은 실행되지 않으므로, 파일 기반 평문 임시 저장에 의존하지 않는다.

1. **인메모리 IPC 기본 전달**: Pass 간 `Document IR` 전달은 원칙적으로 디스크를 거치지 않는 메모리 파이프/공유 메모리를 사용한다.
2. **암호화 임시 저장소(대용량 폴백)**: $50\text{ MB}$ 초과 대용량 IR만 OS 임시 폴더가 아닌 앱 전용 비동기화 경로(`%LOCALAPPDATA%\LocalPII\ephemeral\`)에 **메모리 상주 일회용 AES-256-GCM 세션 키**로 암호화해 기록한다(프로세스 종료 시 키 소멸로 복호화 불가).
3. **클라우드 동기화 경로 차단**: 임시 저장소 및 격리 큐 경로가 OneDrive, Google Drive, Dropbox 동기화 디렉터리 하위에 지정되지 않도록 검증·차단한다.
4. **기동 시 잔존물 자동 소거**: Orchestrator 시작 시 이전 비정상 종료로 남은 암호화 임시 파일과 미완료 스테이징 파일을 즉시 삭제한다.
5. **원자적 출력 승격**: 검증(V7) 최종 승인 전에는 사용자 출력 폴더에 파일을 생성하지 않고, 전용 스테이징 영역에서 검증을 마친 뒤 원자적으로 이동한다.

### 3.3 다중 위치 역매핑 공통 데이터 모델 (`Document IR`)

유니코드 정규화(NFKC), 분리된 한글 자모 결합, 공백 제거, DOCX/HWPX 다중 텍스트 런 병합, OCR 회전·타일링 좌표 변환, PDF·Office 내 재사용 삽입 이미지를 누락 없이 역변환하기 위해 1:N / N:1 매핑을 지원하는 `SourceSpan` 구조를 사용한다.

> **메모리·IPC 최적화 원칙 (구간 매핑 + 분리형 `GeometryStore`)**: 대용량 문서(예: 100페이지 디지털 PDF, 약 30만 자)에서 문자 1개마다 Pydantic 객체를 생성하면 수백 MB의 힙 오버헤드와 IPC 직렬화 병목이 발생한다. 따라서 문자별 배열 대신 **연속 구간(Interval / Piece-Table) 매핑(`SpanMapping`)**으로 압축해 `bisect` $O(\log K)$ 역매핑을 수행하고, PDF 문자 박스·OCR 다각형 좌표는 페이지별 연속 `np.ndarray(float32)`인 **`GeometryStore`**로 분리해 정수 인덱스(`geom_id`)만 참조한다. 핫패스 IPC 직렬화는 `dataclass(slots=True)` + 경량 바이너리 프레임을 사용하고, Pydantic은 설정·감사 리포트·경계 스키마 검증에 집중한다.

```python
from typing import Literal, Optional
from pydantic import BaseModel, Field

class SourceSpan(BaseModel):
    source_id: str                                # 원본 객체/이미지/XML 파트 식별자
    part_path: Optional[str] = None               # 예: "word/document.xml", "Contents/section0.xml"
    node_id: Optional[str] = None                 # XML XPath 또는 PDF page/text index, XLSX "Sheet1!B14"
    raw_start: int                                # 해당 원본 노드 내 시작 문자 오프셋
    raw_end: int                                  # 해당 원본 노드 내 종료 문자 오프셋
    geom_id: Optional[int] = None                 # GeometryStore 내 페이지별 float32 박스/다각형 배열 인덱스
    polygon: Optional[list[tuple[float, float]]] = None  # 소량 다각형/최종 확정 후보 직렬화용 (회전 텍스트 대응)
    coordinate_space: Literal["PDF_PT", "IMAGE_PX", "TILE_PX", "TEXT_ONLY"] = "TEXT_ONLY"
    transform_id: Optional[str] = None            # EXIF/회전/타일링 역변환 행렬 참조 ID
    image_frame: Optional[int] = None             # 멀티페이지 TIFF 프레임 또는 PDF 페이지 인덱스

class SpanMapping(BaseModel):
    norm_start: int                               # normalized_text 내 연속 구간 시작(포함)
    norm_end: int                                 # normalized_text 내 연속 구간 종료(미포함)
    sources: list[SourceSpan]                     # 해당 구간에 대응하는 원본 위치 목록 (1:N, N:1 매핑 지원)

class TextSegment(BaseModel):
    segment_id: str
    source_type: Literal["PDF_TEXT", "OCR", "DOCX_XML", "XLSX_CELL", "HWPX_XML", "EMBEDDED_IMG", "QR_TEXT"]
    page: int = 1
    raw_text: str
    normalized_text: str                          # NFKC + 줄바꿈 결합 + OCR 숫자 보정 텍스트
    # 구간(Interval) 정렬 리스트 기반 역매핑 (bisect O(log K) 조회, 문자당 객체 폭증 차단)
    norm_to_source_spans: list[SpanMapping]
    # OCR 등 문자별 정밀 좌표 미제공 시 줄/단어 단위 보수적 마스킹용 폴백 다각형
    fallback_line_polygon: Optional[list[tuple[float, float]]] = None

class PIICandidate(BaseModel):
    entity_type: str
    risk_tier: Literal["TIER_1", "TIER_2", "TIER_3", "VISUAL"]
    segment_id: Optional[str] = None
    page: int = 1
    norm_start: Optional[int] = None
    norm_end: Optional[int] = None
    resolved_spans: list[SourceSpan] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    context_mode: Literal["DUAL_ANCHOR", "CLASSIFIER", "NONE"] = "NONE"
    context_pos: Optional[float] = None
    context_neg: Optional[float] = None
    context_margin: Optional[float] = None
    detectors: list[str]
    is_ocr_fallback_only: bool = False
    hard_positive: bool = False
    has_conflicting_keywords: bool = False
    eligible_for_ignore: bool = False
    inference_error: bool = False
    decision: Literal["REDACT", "REVIEW", "IGNORE", "BLOCK"]
```

> **OCR 부분 좌표 부재 시 보수적 대체 정책**: `RapidOCR`은 기본적으로 텍스트 줄 단위 다각형 좌표를 반환하며 한국어 문자별 정밀 좌표가 보장되지 않는다. 후보 스팬에 해당하는 정밀 문자 좌표를 산출할 수 없는 경우, 누락 위험을 감수하고 임의 비율로 자르지 않고 **해당 단어나 줄 전체(`fallback_line_polygon`)를 보수적으로 마스킹**한다.

### 3.4 권장 프로젝트 디렉터리 구조

```
LocalPII/
├── apps/
│   ├── desktop_gui/          # CustomTkinter 메인 UI, 수동 검수 뷰어, 라이선스 고지 화면
│   └── cli/                  # 배치 테스트·벤치마크용 CLI
├── core/
│   ├── orchestrator/         # 작업 큐, 상태 머신, Worker 수명주기·리소스 제한
│   ├── document_ir/          # Pydantic 기반 SourceSpan, TextSegment, PIICandidate
│   ├── policy/               # PII 유형별 위험도, 우선순위 결정 트리, 스팬 병합기
│   └── security/             # CPU-Only 검증, Ed25519 매니페스트 검증, 암호화 임시저장, 소켓 차단
├── parsers/                  # pdf(pypdfium2+pikepdf), docx, xlsx, hwpx, image
├── detectors/
│   ├── regex/                # 한국어 정규식, 체크섬(보조/가점), NFKC·줄바꿈 결합기
│   ├── dictionary/           # 성씨, 직함, 행정구역, 제외어 사전
│   ├── ner/                  # ONNX 양자화 KoELECTRA NER (256토큰, 32오버랩)
│   ├── semantic/             # E5 ONNX + NumPy 앵커 대조(트랙 A) / 민감문장(트랙 B)
│   ├── ocr/                  # RapidOCR + EXIF 보정 + 회전 재탐지 + 타일링
│   └── vision/               # YuNet + D-FINE-N(Apache-2.0) + zxing-cpp
├── redactors/                # 포맷별 비가역 마스킹, 무손실 재인코딩, 숨김 데이터 소거
├── validators/               # V1~V7 독립 사후 검증 및 최종 승인 게이트
├── workers/                  # 독립 실행 진입점 (vision_worker, nlp_worker 등)
├── models/                   # 외부 분리 모델 + tokenizer + anchors + manifest.json + manifest.sig
├── training/                 # venv_train 전용 (청정 합성데이터, 학습, 동일토크나이저 증류, 양자화 비교)
├── configs/                  # policies.yaml, thresholds.yaml, regex_rules.yaml, allowlists.yaml
├── tests/                    # unit, integration, security, accuracy, adversarial, performance
└── packaging/                # PyInstaller spec (--onedir), Inno Setup, requirements.lock, SBOM, THIRD_PARTY_LICENSES.txt
```

---

## 4. 규칙 기반 필터 명세 (정규식 · 체크섬 · 사전 · OCR 오류 보완)

### 4.1 핵심 설계 원칙 (체크섬 기각 정책 폐기 및 탐지 범위 확장)

1. **체크섬 실패 시 즉시 기각 금지 (보안 정책 정합성)**: 체크섬과 달력 날짜 검사는 개인정보 존재를 부정하는 차단기가 아니라 **신뢰도 보정 및 검수 분기 수단**이다. OCR 오독으로 숫자 1자리가 틀어져 체크섬이나 날짜가 깨진 실제 PII를 버리지 않도록, 실패 시에도 **문맥 키워드 존재 또는 OCR 출처인 경우 `REVIEW` 후보로 유지**한다.
2. **전각·유니코드 숫자 정규화 및 분절 결합**: 탐지 전 중앙 정규화기가 `unicodedata.normalize("NFKC", text)`로 전각 숫자·기호(`０-９`, `－`)를 표준화하고, PDF 줄바꿈이나 표 셀 경계에서 끊긴 식별자를 결합 스캔한 뒤 `norm_to_source_spans`로 원본 다중 좌표에 역매핑한다. 규칙 엔진(`ko_rules.py`)은 오프셋 불일치를 막기 위해 원문을 독자 정규화하지 않고 반드시 중앙 정규화기가 생성한 `TextSegment.normalized_text`를 입력으로 사용한다.
3. **한글 경계 안전, 수평 구분자 제한 및 OCR 이중 스캔**: 숫자형 패턴은 `(?<![0-9]) ... (?![0-9])` 경계를 사용한다. **규칙 엔진의 구분자는 수평 공백·하이픈(`[ -]`, RRN/PHONE은 `[-. ]`)으로 엄격히 제한**해 `\n`·`\t`로 인한 표 인접 열·줄바꿈 숫자 오탐(`QA-002` 악화)을 차단하며, 줄바꿈으로 끊긴 식별자는 중앙 정규화기의 줄바꿈 결합 패스에서만 처리한다. OCR 출처 텍스트에는 원본 스캔과 숫자 보정 사본(`O/o -> 0`, `I/l/| -> 1`, `S -> 5`, `B -> 8`) 스캔을 병행한다.
4. **넓은 후보 포착 후 후속 정밀 판별 및 Tier-2 충돌 억제**: 하이픈 없는 숫자열, 2그룹 계좌번호, 13~19자리 카드번호(Visa·Mastercard `2221`~`2720`·Amex 4-6-5·JCB·Diners·UnionPay·국내 `9xxx` 포함) 등 변형 형식을 폭넓게 포착하되, `PHONE`/`BIZ_NUM`/`CORP_NUM`과 동일 오프셋으로 겹치는 `BANK_ACCOUNT` 중복 매칭은 Tier-2 내부 우선순위 규칙으로 정리한 뒤 문맥 키워드·NER·공통 문맥 근거(`ContextEvidence`)로 최종 결정한다.

### 4.2 한국형 PII 정규식 및 검증 알고리즘 명세표

| 유형 코드 | 등급 | 정규식 패턴 (중앙 정규화 `normalized_text` 기준, 수평 구분자 전용) | 체크섬·문맥 검증 로직 (실패 시 기각 금지) | 신뢰도 범위 |
| :--- | :--- | :--- | :--- | :--- |
| **`RRN`** (주민등록번호) | **Tier-1** | `(?<![0-9])(\d{2})(0[1-9]\|1[0-2])(0[1-9]\|[12]\d\|3[01])[-. ]?([1-4]\d{6})(?![0-9])`<br>*(OCR/키워드 폴백: `(?<![0-9])\d{6}[-. ]?[1-4]\d{6}(?![0-9])`)*<br>*(부분 마스킹: `(?<![0-9])\d{6}[-. ]?[1-4][*\dxX●]{6}(?![0-9])`)* | 2020년 10월 이후 체크섬 폐지 반영 $\to$ 구식 체크섬 통과 시 `0.98`, 미통과 시 `0.85`(강제 마스킹). 달력 오류라도 `주민` 키워드 또는 OCR 출처면 `0.60` `REVIEW` 유지. **직전 15자 이내 최인접 라벨이 `법인`이면 `CORP_NUM` 우선** | `0.60 ~ 0.98` |
| **`FGN`** (외국인등록번호) | **Tier-1** | `(?<![0-9])(\d{2})(0[1-9]\|1[0-2])(0[1-9]\|[12]\d\|3[01])[-. ]?([5-8]\d{6})(?![0-9])`<br>*(OCR/키워드 폴백 동일 적용)* | **외국인등록번호 전용 구식 체크섬** 적용(가점 전용). 2020년 10월 이후 폐지 반영해 미통과 시에도 `0.85` 유지, 날짜 오류+OCR/키워드 시 `REVIEW` 유지 | `0.60 ~ 0.98` |
| **`PASSPORT`** (여권번호) | **Tier-1** | `(?<![A-Za-z0-9])([MSGRDmsgrd]\d{3}[A-Za-z]\d{4}\|[MSGRDmsgrd]\d{8})(?![A-Za-z0-9])` | 신형/구형 전자여권 형식. `여권/passport` 키워드 동반 시 `0.95`, 단독 출현 시 `0.78` | `0.78 ~ 0.95` |
| **`DRIVER_LICENSE`** (운전면허번호) | **Tier-1** | `(?<![가-힣0-9])((?:서울\|부산\|대구\|인천\|광주\|대전\|울산\|경기\|강원\|충북\|충남\|전북\|전남\|경북\|경남\|제주\|1[1-9]\|2[0-8])[- ]?\d{2}[- ]?\d{6}[- ]?\d{2})(?![0-9])` | 지역명 또는 2자리 지역코드(`11~28`) + 연도2 + 일련6 + 검증2 형식 | `0.95` |
| **`CREDIT_CARD`** (신용카드번호) | **Tier-1** | `(?<![0-9])((?:4\d{3}\|5[1-5]\d{2}\|2(?:22[1-9]\|2[3-9]\d\|[3-6]\d{2}\|7[01]\d\|720)\|3[47]\d{2}\|35(?:2[89]\|[3-8]\d)\|3(?:0[0-5]\|[689]\d)\d\|6011\|65\d{2}\|62\d{2}\|9\d{3})(?:[ -]?\d){9,15})(?![0-9])` | **Amex 4-6-5·JCB·Diners·Mastercard `2221~2720`·UnionPay·국내 `9xxx` 전 형식(13~19자리)** 지원. 코드에서 **구분자 일관성 검사 및 후행 공백 숫자 분리 접두어 Luhn 검사** 수행(예: `"4111-... 2026"` 오병합 방지). **Luhn 통과 시 `0.96` (`REDACT`)**; 실패 시에도 카드 키워드·OCR 출처면 `0.55` `REVIEW` 유지 | `0.55 ~ 0.96` |
| **`PHONE`** (전화번호) | **Tier-2** | `(?<![0-9])((?:\+?82[- ]?)?0?(?:1[016789]\|2\|3[1-3]\|4[1-4]\|5[1-5]\|6[1-4]\|70)[-. )]? ?\d{3,4}[-. ]?\d{4})(?![0-9])` | `010` 휴대전화 고신뢰(`0.92`). 대표번호(`1588/1577/1644/1800` 등)는 제외 규칙 적용 | `0.80 ~ 0.92` |
| **`EMAIL`** (이메일) | **Tier-2** | `(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]+\.[A-Za-z]{2,15})(?![A-Za-z0-9._%+-])` | 유효 TLD 검증. `noreply@`, `support@`, `info@` 등 공용 메일은 `REVIEW` 분기 | `0.93` |
| **`BANK_ACCOUNT`** (계좌번호) | **Tier-2** | **구분자형**: `(?<![0-9])(\d{2,6}[- ]\d{2,8}(?:[- ]\d{1,7}){0,2})(?![0-9])`<br>**무구분자형**: `(?<![0-9])(\d{10,16})(?![0-9])` | 총 숫자 **10~16자리**(2·3·4그룹 및 은행별 가변 형식 지원, `\n`/`\t` 배제). 무구분자형은 은행/계좌 긍정 키워드 동반 시 탐지. 부정 키워드 공존 시 혼재 플래그(`has_conflicting_keywords=True`)로 보수적 `REVIEW` 유도 | `0.40 ~ 0.90` |
| **`BIZ_NUM`** (사업자등록번호) | **Tier-2** | `(?<![0-9])(\d{3}[- ]?\d{2}[- ]?\d{5})(?![0-9])` | 하이픈 유무 모두 지원(무구분자는 `사업자` 문맥 결합). 국세청 체크섬 통과 시 `0.94`; **체크섬 실패 시에도 `사업자` 키워드/OCR 출처면 `0.48`로 하향 후 문맥 검증/`REVIEW` 유지** | `0.48 ~ 0.94` |
| **`CORP_NUM`** (법인등록번호) | **Tier-2** | `(?<![0-9])(\d{6}[- ]?\d{7})(?![0-9])` | **직전 15자 이내 최인접 `법인` 키워드 동반 시 우선 매칭(RRN과 충돌 방지)**. 법인 체크섬(교대 가중치 `1,2`) 통과 시 `0.92`, 실패 시 `0.50` 신뢰도 보정 | `0.50 ~ 0.92` |
| **`VEHICLE_NO`** (차량번호) | **Tier-2** | `(?<![0-9가-힣])((?:서울\|부산\|대구\|인천\|광주\|대전\|울산\|세종\|경기\|강원\|충북\|충남\|전북\|전남\|경북\|경남\|제주)? ?\d{2,3} ?[가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주아바사자하허호배] ?\d{4})(?![0-9])` | 국토부 용도기호 37자 화이트리스트 매칭 | `0.90` |
| **`DOB`** (생년월일) | **Tier-2** | **표준(구분자/무구분 8자리)**: `(?:생년월일\|출생일\|생일)[ ]*[:：]?[ ]*((?:19\|20)\d{2}(?:[.\-/년 ]+(?:0?[1-9]\|1[0-2])[.\-/월 ]+(?:0?[1-9]\|[12]\d\|3[01])일?\|(?:0[1-9]\|1[0-2])(?:0[1-9]\|[12]\d\|3[01])))(?![0-9])`<br>*(OCR 월/일 오류 폴백: `(?:생년월일\|출생일\|생일)[ ]*[:：]?[ ]*((?:19\|20)\d{2}(?:[.\-/년 ]+\d{1,2}[.\-/월 ]+\d{1,2}일?\|\d{4}))(?![0-9])`)* | 명시적 키워드 동반 시 구분자형·8자리(`19950315`) 모두 탐지. 달력/월·일 범위가 깨져도 키워드 동반 또는 OCR 출처면 `0.55` `REVIEW` 후보 유지 | `0.55 ~ 0.88` |
| **`ADDRESS`** (상세주소) | **Tier-2** | `(?:서울\|부산\|대구\|인천\|광주\|대전\|울산\|세종\|경기\|강원\|충북\|충남\|전북\|전남\|경북\|경남\|제주)(?:특별시\|광역시\|특별자치시\|특별자치도\|도)?[ ]+[가-힣]{1,6}(?:시\|군\|구)[ ]+[가-힣0-9· ]{1,25}(?:로\|길\|동\|읍\|면)[ ]+\d+(?:-\d+)?(?:[ ]*[,(]?[ ]*(?:\d+동[ ]*\d+호\|\d+층\|지하 ?\d+층\|[가-힣A-Za-z0-9]+(?:아파트\|빌라\|오피스텔\|타워)[ ]*\d*동?[ ]*\d*호?))?` | 시/도 + 시/군/구 + 도로명/지번 + 상세 동·호수. NER 주소 스팬과 병합 확장 | `0.86` |
| **`EMP_STU_ID`** (사번·학번) | **Tier-2** | `(?:사번\|사원번호\|학번\|수험번호\|군번\|환자번호\|차트번호)[ ]*[:：#]?[ ]*([A-Za-z0-9-]{5,15})` | 키워드 앵커 기반 포착 후 값(그룹 1) 마스킹 | `0.85` |
| **`USER_ID`** (계정 ID) | **Tier-2** | `(?:아이디\|계정\|ID\|Login[ ]*ID\|SNS\|인스타\|카카오톡[ ]*ID)[ ]*[:：]?[ ]*(@?[A-Za-z0-9._-]{4,30})` | 키워드 앵커 동반 시 포착(일반 영단어·시스템 상수 오탐 방지) | `0.82` |
| **`IP_MAC`** (IPv4·IPv6·MAC) | **Tier-2** | **IPv4**: `(?<![0-9.])((?:25[0-5]\|2[0-4]\d\|1?\d?\d)(?:\.(?:25[0-5]\|2[0-4]\d\|1?\d?\d)){3})(?![0-9.])`<br>**IPv6**: 후보 토큰 `(?<![0-9A-Fa-f:])([0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){2,7}(?:\.\d{1,3}){0,3})(?![0-9A-Fa-f:])` + **`ipaddress.IPv6Address()` 표준 파서 검증**<br>**MAC**: `(?<![0-9A-Fa-f:-])((?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2})(?![0-9A-Fa-f:-])` | IPv6는 중간 `::` 압축(`2001:db8::1`, `fe80::1ff:...`) 및 IPv4-매핑 포함 RFC 4291 100% 검증(ReDoS 차단). 버전 문자열(`v1.2.3.4`), 루프백(`127.0.0.1`, `::1`), 미지정(`0.0.0.0`, `::`) 제외 | `0.82 ~ 0.88` |

### 4.3 주요 체크섬 수학적 정의 (모두 보조·가점 전용, 단독 기각 금지)

* **신용카드 Luhn 체크섬**: 오른쪽 끝에서 짝수 번째 자리 숫자를 2배하고 $9$를 초과하면 $9$를 뺀 합이 $10$의 배수인지 판별한다.
  $$\sum_{i=1}^{n} f(d_i) \equiv 0 \pmod{10}$$
* **사업자등록번호 10자리 체크섬**: 가중치 $w = [1, 3, 7, 1, 3, 7, 1, 3, 5]$에 대해,
  $$S = \sum_{i=1}^{9} (d_i \cdot w_i) + \left\lfloor \frac{d_9 \cdot 5}{10} \right\rfloor, \qquad (10 - (S \bmod 10)) \bmod 10 = d_{10}$$
* **법인등록번호 13자리 체크섬**: 교대 가중치 $w = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2]$에 대해,
  $$(10 - (\sum_{i=1}^{12} d_i \cdot w_i \bmod 10)) \bmod 10 = d_{13}$$
* **주민등록번호 구식 체크섬 (가점 전용)**: 가중치 $w = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]$에 대해,
  $$c_{\text{rrn}} = \left(11 - \left(\sum_{i=1}^{12} d_i \cdot w_i \bmod 11\right)\right) \bmod 10$$
* **외국인등록번호 구식 체크섬 (가점 전용)**: 동일 가중치 $w$의 합 $S_{\text{fgn}} = \sum_{i=1}^{12} d_i \cdot w_i$에 대해(2020년 10월 이전 규칙),
  $$c_{\text{fgn}} = \left(\left(11 - (S_{\text{fgn}} \bmod 11)\right) \bmod 10 + 2\right) \bmod 10$$

### 4.4 규칙 기반 필터 구현 스켈레톤 (`detectors/regex/ko_rules.py`)

```python
import calendar
import ipaddress
import re
from dataclasses import dataclass

@dataclass
class RegexMatch:
    entity_type: str
    risk_tier: str
    start: int
    end: int
    confidence: float
    detectors: list[str]
    is_ocr_fallback_only: bool = False
    has_conflicting_keywords: bool = False

BANK_KEYWORDS = re.compile(
    r"(계좌|입금|출금|예금주|송금|이체|환불|국민|신한|우리|하나|농협|기업|카카오뱅크|토스뱅크|케이뱅크|새마을|우체국|수협|신협|부산은행|대구은행|광주은행|전북은행|경남은행|제주은행|SC제일|씨티)"
)
NON_ACCOUNT_KEYWORDS = re.compile(
    r"(주문번호|송장|운송장|등기번호|시리얼|S/N|모델명|품번|제품번호|바코드|문서번호|시행|관리번호|접수번호|버전|ver\.?)"
)
CARD_KEYWORDS = re.compile(r"(카드|신용카드|체크카드|결제|승인|VISA|MASTER|AMEX|JCB|DINERS|BC|국민카드|신한카드|삼성카드|현대카드|롯데카드)")
BIZ_KEYWORDS = re.compile(r"(사업자|사업자번호|사업자등록번호|등록번호|공급자)")
CORP_KEYWORDS = re.compile(r"(법인등록번호|법인번호|법인)")
RRN_KEYWORDS = re.compile(r"(주민|주민번호|주민등록번호|외국인등록번호|신분증)")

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
    """직전 15자 이내에서 법인 키워드가 주민 키워드보다 더 가깝게 선행하는지 판별."""
    pre = text[max(0, start - 15): start]
    corp_hits = list(CORP_KEYWORDS.finditer(pre))
    if not corp_hits:
        return False
    rrn_hits = list(RRN_KEYWORDS.finditer(pre))
    if not rrn_hits:
        return True
    return corp_hits[-1].end() > rrn_hits[-1].end()

def _extract_valid_card_span(raw_span: str) -> tuple[str, int, bool]:
    """구분자 일관성 확인 및 후행 공백 숫자 분리 접두어 Luhn 검사(예: '4111-... 2026' 방지)."""
    # 하이픈 그룹 뒤에 공백으로 이어진 후행 숫자는 우선 분리해 접두어부터 검사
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
    digits = re.sub(r"\D", "", raw_span)
    return digits, len(raw_span), False

def scan_rule_based(normalized_text: str, is_ocr_source: bool = False) -> list[RegexMatch]:
    """반드시 중앙 정규화기가 생성한 normalized_text를 그대로 입력받는다(독자 NFKC 금지)."""
    text = normalized_text
    results: list[RegexMatch] = []

    # 1. 주민등록번호 / 외국인등록번호 / 법인등록번호 (직전 15자 최인접 '법인' 라벨 우선 분기)
    id13_pat = re.compile(r"(?<![0-9])(\d{2})(\d{2})(\d{2})[-. ]?(\d{7})(?![0-9])")
    for m in id13_pat.finditer(text):
        yy, mm, dd, tail = m.groups()
        digits13 = f"{yy}{mm}{dd}{tail}"
        if _is_corp_nearest_label(text, m.start()):
            has_cs = check_corp_num(digits13)
            conf = 0.92 if has_cs else 0.50
            det = ["REGEX", "CORP_CHECKSUM"] if has_cs else ["REGEX", "CORP_CS_FAIL_FALLBACK"]
            results.append(RegexMatch("CORP_NUM", "TIER_2", m.start(), m.end(), conf, det))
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
        if valid_date:
            conf = 0.98 if has_cs else 0.85
            det = ["REGEX", "LEGACY_CHECKSUM"] if has_cs else ["REGEX"]
            results.append(RegexMatch(etype, "TIER_1", m.start(), m.end(), conf, det))
        else:
            results.append(RegexMatch(etype, "TIER_1", m.start(), m.end(), 0.60, ["REGEX", "OCR_DATE_FALLBACK"], is_ocr_fallback_only=True))

    # 2. 신용카드번호 (Visa/MC/Amex 4-6-5/JCB/Diners/UnionPay/국내 9xxx, 13~19자리, 수평 구분자 전용)
    card_pat = re.compile(
        r"(?<![0-9])((?:4\d{3}|5[1-5]\d{2}|2(?:22[1-9]|2[3-9]\d|[3-6]\d{2}|7[01]\d|720)|3[47]\d{2}|35(?:2[89]|[3-8]\d)|3(?:0[0-5]|[689]\d)\d|6011|65\d{2}|62\d{2}|9\d{3})(?:[ -]?\d){9,15})(?![0-9])"
    )
    for m in card_pat.finditer(text):
        digits, span_len, luhn_ok = _extract_valid_card_span(m.group(1))
        if not (13 <= len(digits) <= 19):
            continue
        end_pos = m.start() + span_len
        ctx = text[max(0, m.start() - 25): min(len(text), end_pos + 25)]
        if luhn_ok:
            results.append(RegexMatch("CREDIT_CARD", "TIER_1", m.start(), end_pos, 0.96, ["REGEX", "LUHN"]))
        elif is_ocr_source or CARD_KEYWORDS.search(ctx):
            results.append(RegexMatch("CREDIT_CARD", "TIER_1", m.start(), end_pos, 0.55, ["REGEX", "LUHN_FAIL_FALLBACK"], is_ocr_fallback_only=True))

    # 3. 사업자등록번호 (수평 구분자 전용, 체크섬 실패 시 조건부 REVIEW 유지)
    biz_pat = re.compile(r"(?<![0-9])(\d{3}[- ]?\d{2}[- ]?\d{5})(?![0-9])")
    for m in biz_pat.finditer(text):
        raw_span = m.group(1)
        digits = re.sub(r"\D", "", raw_span)
        has_sep = bool(re.search(r"[- ]", raw_span))
        ctx = text[max(0, m.start() - 20): min(len(text), m.end() + 20)]
        has_kw = bool(BIZ_KEYWORDS.search(ctx))
        if not has_sep and not has_kw:
            continue
        if check_biz_num(digits):
            results.append(RegexMatch("BIZ_NUM", "TIER_2", m.start(), m.end(), 0.94, ["REGEX", "BIZ_CHECKSUM"]))
        elif has_kw or is_ocr_source:
            results.append(RegexMatch("BIZ_NUM", "TIER_2", m.start(), m.end(), 0.48, ["REGEX", "BIZ_CS_FAIL_FALLBACK"]))

    # 4. 계좌번호 (수평 구분자형 + 무구분자 10~16자리, \n·\t 배제)
    acct_sep_pat = re.compile(r"(?<![0-9])(\d{2,6}[- ]\d{2,8}(?:[- ]\d{1,7}){0,2})(?![0-9])")
    acct_plain_pat = re.compile(r"(?<![0-9])(\d{10,16})(?![0-9])")
    seen_spans: set[tuple[int, int]] = set()

    for pat, is_plain in ((acct_sep_pat, False), (acct_plain_pat, True)):
        for m in pat.finditer(text):
            span = (m.start(), m.end())
            if span in seen_spans:
                continue
            digits = re.sub(r"\D", "", m.group(1))
            if not (10 <= len(digits) <= 16):
                continue
            ctx = text[max(0, m.start() - 30): min(len(text), m.end() + 30)]
            has_pos = bool(BANK_KEYWORDS.search(ctx))
            has_neg = bool(NON_ACCOUNT_KEYWORDS.search(ctx))
            if is_plain and not has_pos:
                continue
            seen_spans.add(span)
            conflict = has_pos and has_neg
            conf = 0.90 if (has_pos and not has_neg) else (0.65 if conflict else (0.40 if has_neg else 0.55))
            results.append(RegexMatch("BANK_ACCOUNT", "TIER_2", m.start(), m.end(), conf, ["REGEX", "CTX_KEYWORD"], has_conflicting_keywords=conflict))

    # 5. IPv6 (중간 :: 압축 포함, 표준 ipaddress.IPv6Address 검증으로 ReDoS 차단)
    ipv6_cand = re.compile(r"(?<![0-9A-Fa-f:])([0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){2,7}(?:\.\d{1,3}){0,3})(?![0-9A-Fa-f:])")
    for m in ipv6_cand.finditer(text):
        tok = m.group(1)
        try:
            addr = ipaddress.IPv6Address(tok)
        except ValueError:
            continue
        if addr.is_loopback or addr.is_unspecified:
            continue
        results.append(RegexMatch("IP_MAC", "TIER_2", m.start(1), m.end(1), 0.86, ["REGEX", "IPV6_STDLIB"]))

    return results
```

---

## 5. AI 모델 구성 (100% 상용 가능 Permissive 스택)

### 5.1 모델 스택 확정안

기존 `klue/roberta-base`(CC BY-SA 4.0)와 `Ultralytics YOLO`(AGPL-3.0)를 완전히 제거하고, **전 모델 Apache-2.0 / MIT 계열**로 통일한다.

| 역할 | 선정 모델 | 라이선스 | 네이티브(무학습) 가동 | 배포 포맷 | 파인튜닝 및 운영 전략 | 비고 |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **교사 NER (조건부 기준선)** | **`monologg/koelectra-base-v3-discriminator`** (110M) | **Apache-2.0** | **불가 (0%)**<br>*(분류 헤드 없음)* | 조건부 교사 또는 고정밀 단일 INT8(약 110 MB) | `small` 단독 학습으로 목표 미달 시에만 `bf16` 교사 파인튜닝 및 KL 증류 수행 | **학생 모델과 토크나이저 100% 동일** $\to$ 필요 시 토큰 단위 로짓 증류 직결 |
| **배포 NER (초경량 주력)** | **`monologg/koelectra-small-v3-discriminator`** (14M) | **Apache-2.0** | **불가 (0%)**<br>*(분류 헤드 없음)* | ONNX 양자화 (약 15~20 MB) | **직접 파인튜닝 우선 검증**(Multi-Task로 트랙 A/B 흡수 검토) 후 필요 시에만 증류 비교 | `max_length=256`, `stride=224`(`overlap=32`), 경계 최대 거리 로짓 채택 |
| **의미론적 유사도 검증** | **`dragonkue/multilingual-e5-small-ko-v2`** (384d) | **Apache-2.0** *(원본 MIT)* | **가능**<br>*(앵커로 즉시 동작)* | ONNX 양자화 (약 113 MB) + `anchors.npy` + `anchors_meta.json` | **Phase 1 네이티브 고정 실측** $\to$ Phase 2에서 **네이티브 고정 유지 vs `KoELECTRA` Multi-Task 통합 제거** 결정 | 파인튜닝은 두 경로로 합격선 미달 시에만 수행(배치 충돌 방지 샘플링 적용) |
| **한국어 OCR** | **`RapidOCR`** (`PP-OCRv5_mobile` Korean ONNX) | **Apache-2.0** | **가능 (고정)** | ONNX CPU (약 20~30 MB 로컬 번들) | 사전학습 경량 `mobile` 모델 고정 사용(`server` 대형 모델 금지) | 자동 다운로드 비활성화, 모델 경로 로컬 고정 |
| **얼굴 탐지** | **`OpenCV YuNet`** (`face_detection_yunet`) | **MIT** | **가능 (고정)** | ONNX FP32 | 사전학습 모델 그대로 사용 | 원거리·소형 얼굴은 $2 \times 2$ 타일링($15\%$ 오버랩) + 전체 패스 병행 |
| **커스텀 시각 탐지** | **`D-FINE-N`** (Nano, NMS-free) *(대안: `YOLOX-Nano` / `RT-DETR`)* | **Apache-2.0** | **불가 (0%)**<br>*(COCO 80종 전용)* | ONNX **FP32** 유지 | **Phase 4 격리**: `LICENSE_PLATE`, `ID_CARD`, `STAMP`, `SIGNATURE` 4종 청정 학습 | **AGPL 완전 배제**, 검증 통과 클래스만 순차 UI 활성화 |
| **QR·바코드 탐지** | **`zxing-cpp`** + `OpenCV QRCodeDetector` | **Apache-2.0** | **가능 (고정)** | 네이티브 CPU 라이브러리 | 학습 불필요 (Phase 1 네이티브 베이스라인 포함) | 탐지 시 디코딩 텍스트 NLP 검사 또는 보수적 마스킹 |
| **합성 데이터 교사 LLM** *(학습 전용)* | **`Qwen2.5-7B-Instruct` (4-bit 주력)** *(보조: `14B` Q4 오프로드)* | **Apache-2.0** | 학습 전용 | 개발 PC(RTX 4070S 12GB) 전용 (`venv_train`) | 문서 템플릿·슬롯·하드 네거티브 생성 전용 (배포판 미포함) | 12GB VRAM 실가동 기준, 상업적 파생 데이터 제약 없음 |

### 5.2 네이티브(무학습) 베이스라인 실측 및 모델·튜닝 다이어트 전략

다수 모델과 48개 개별 임계값 결합으로 인한 튜닝 복잡도 및 CPU 지연 병목을 통제하기 위해, **실측 데이터 기반으로 학습 대상 모델 수를 최소화하는 단계적 분기 전략**을 적용한다.

1. **Phase 1 네이티브 베이스라인(학습 모델 0건) 선실측**:
   * 구성: `규칙/체크섬/사전` + `RapidOCR`(고정) + `YuNet`(고정) + `zxing-cpp`(고정) + **`네이티브 E5`(파인튜닝 없이 전역·그룹 임계값 2~6개만 사용)**.
   * 선택 비교군(비정형 텍스트 무학습 기준선 확인용): `KoELECTRA-*-discriminator`는 네이티브 NER이 불가(0%)하므로, `PERSON`/`ADDRESS`/`ORG`/`TITLE`의 무학습 참고 기준선이 필요할 경우 Zero-shot Apache-2.0 NER인 **`urchade/gliner_multi-v2.1`** *(반드시 Apache-2.0인 `v2.1` 고정; `urchade/gliner_multi` v0는 `CC-BY-NC-4.0`이므로 사용 금지)* 을 벤치마크 전용 비교군으로 별도 계측할 수 있다.
   * 목적: 파인튜닝 착수 전에 정형 PII·OCR·얼굴·QR·네이티브 E5의 실제 Recall/Precision, 수동 검수율(`QA-002`), CPU 처리 시간(`PERF-003`), 피크 RAM(`PERF-001/002`) 기준선을 확보한다.
2. **Phase 2 진입 게이트 — NLP 모델 다이어트 3갈래 의사결정**:
   * **경로 1 (단일 Multi-Task 통합안, 최우선 검토)**: `KoELECTRA` **단일 모델**에 39 BIO NER + 하드 네거티브 문맥 판별(트랙 A 흡수) + 서술형 민감문장 6종 분류 헤드(트랙 B 흡수)를 통합해 **`E5` 모델을 배포판에서 제거**한다.
     * 기대 효과: 학습 NLP 모델 `1개`로 축소, 임계값 `48개 → 2~4개`(확률 상한/하한+온도 보정), 배포 용량 `-115 MB`, 피크 RAM `-250 MB+`, 문서당 트랜스포머 1회 통과로 `PERF-003` 달성 유리.
   * **경로 2 (절충안 — `E5` 네이티브 고정)**: Phase 1 실측에서 네이티브 `E5`의 속도·RAM·정확도가 충분하고 무학습 앵커 확장성이 필요할 경우, **`E5`는 파인튜닝 없이 고정(전역/그룹 임계값 4~6개)**하고 `KoELECTRA` NER 1개만 학습한다.
   * **경로 3 (원안 전체 학습)**: 경로 1·2로 `AI-002/003/005` 출시 합격선에 미달할 때만 `E5` 대조 학습을 추가한다.
3. **교사→학생 증류 조건부 적용**: `KoELECTRA-small` 직접 파인튜닝(또는 `base` INT8의 CPU 속도 실측)을 먼저 검증하고, 목표 대비 성능이 부족할 때만 `base → small` KL 증류 파이프라인을 가동한다.
4. **시각 커스텀 모델(`D-FINE-N`) Phase 4 완전 격리**: Phase 1~3 동안 CV는 고정 3종(`RapidOCR`, `YuNet`, `zxing-cpp`)만 운용해 튜닝 축을 텍스트에 집중시키고, Phase 4에서 `D-FINE-N` 4개 클래스를 독립 학습해 검증 통과 클래스만 순차 활성화한다.

### 5.3 임베딩 앵커 뱅크, CPU 지연 최적화 및 OCR 보정 규칙

* **앵커 뱅크 스키마 (`anchors_meta.json`)**: `E5` 사용 시 각 벡터 인덱스에 `entity_type`, `track` (`TRACK_A` | `TRACK_B`), `polarity` (`POS` | `NEG`), `model_id`, `quantization_type`, `model_sha256`, **`query_prefix`(`"query: "`) / `passage_prefix`(`"passage: "`) 규약**을 기록한다. `anchors.npy`는 반드시 **최종 확정된 배포용 양자화 ONNX 모델**로 인코딩하고 L2 정규화를 적용한다.
* **E5 트랙 B CPU 지연 최적화**: `E5`를 유지할 경우 슬라이딩 청크의 `max_length=128` 제한, 토큰 길이순 정렬 동적 배치(batch 8~16), 문서 내 반복 문장(머리글·표 헤더) 해시 캐싱으로 CPU 지연을 억제한다.
* **OCR 3단계 안전 전략**: ① `PIL.ImageOps.exif_transpose()`로 EXIF 방향 픽셀 선반영 $\to$ ② `Global.use_cls=False`로 1차 고속 실행 $\to$ ③ 페이지 평균 신뢰도 $0.65$ 미만 또는 텍스트 극소 시 $90^\circ / 180^\circ / 270^\circ$ 회전 재탐지 자동 수행(역변환 행렬을 `transform_id`로 보관).

---

## 6. 포맷별 비가역 마스킹 (AGPL-Free PDF 엔진), 허용 목록 검증 및 사후 검증 (V1~V7)

### 6.1 포맷별 출력 정책 및 허용 목록 기반 객체 통제

`PyMuPDF`(AGPL-3.0)를 제거하고 **`pypdfium2`(Apache-2.0 / BSD-3-Clause) + `pikepdf`(MPL-2.0) + `Pillow`(MIT-CMU)** 조합으로 PDF 엔진을 교체한다. PDF 내부 폰트 서브셋·CMap·공유 XObject 잔존 위험을 원천 차단하기 위해, **PII가 탐지된 페이지만 고해상도 무손실 래스터 이미지로 교체하는 '하이브리드 일반 보안 모드'** 와 **'최고 보안 전페이지 래스터 모드'** 를 제공한다.

| 입력 형식 | 기본 출력 형식 | 사용 라이브러리 (라이선스) | 비가역 마스킹 및 숨김 데이터 소거 절차 | 허용 목록·위험 객체 차단 정책 |
| :--- | :--- | :--- | :--- | :--- |
| **`JPG`/`JPEG`** | **`PNG` (무손실 기본)** *(호환 모드 시 `JPEG` 선택)* | `Pillow` (MIT-CMU), `opencv-python-headless` (Apache-2.0) | `bbox` + 4~8px 패딩에 `(0, 0, 0)` 덮어쓰기 $\to$ 순수 픽셀 배열만 새 객체로 복사해 재인코딩(EXIF·GPS·XMP·IPTC·원본 썸네일 전량 폐기) | Decompression Bomb(해상도 상한) 감지 시 차단 |
| **`PNG` / `TIFF`** | **`PNG` / 무손실 `TIFF`** | `Pillow`, `opencv-python-headless` | 멀티페이지 `TIFF` 전 프레임 순회 마스킹, 부가 이미지 디렉터리 및 메타데이터 소거 | 비정상 IFD/메타 구조 시 차단 |
| **`PDF` (하이브리드 일반 보안)** | **`PDF`** | **`pypdfium2`** (Apache-2.0 / BSD-3) + **`pikepdf`** (MPL-2.0) + `Pillow` | 1. `pikepdf` 사전 Preflight(`/OCProperties`, `/AcroForm`, `/XFA`, `/JS`, `/EmbeddedFiles`, `/StructTreeRoot`, `/Annots`, `/Outlines`) 검사.<br>2. `pypdfium2`로 `MediaBox`/`CropBox`/`/Rotate` 통합 좌표 변환 기반 텍스트·문자 좌표(`get_charbox`) 추출 및 **페이지 단위 스트리밍 처리**(RAM 1~2페이지 고정). **`CropBox` 외부 클리핑 텍스트 발견 시 해당 페이지 래스터 승격**.<br>3. **원본 제자리 수정 금지**: 새 빈 `pikepdf.Pdf.new()`를 생성해 PII 미탐지 페이지는 **허용 키 화이트리스트(`/Type`, `/MediaBox`, `/CropBox`, `/Rotate`, `/Resources`, `/Contents`, `/UserUnit`)만 정제 복사**(`/Annots`·`/Metadata`·`/PieceInfo`·`/StructParents`·`/AA` 제거)하고, PII 탐지 페이지는 **적응형 DPI(텍스트 250~300 DPI + 흑백은 8-bit Grayscale / 스캔·사진은 원본 네이티브 해상도 이하 및 150~200 DPI 캡)** 렌더링 $\to$ 픽셀 `(0, 0, 0)` 직접 마스킹 $\to$ 무손실 FlateDecode(PNG Predictor) 이미지 페이지로 교체.<br>4. `docinfo`/XMP/첨부/JS/Form/북마크/태그트리 소거 후 비증분 저장 | OCG·Form·JS·미분류 스트림·검증 불가 구조 발견 시 **최고 보안 전페이지 래스터 모드로 자동 승격 또는 격리** |
| **`PDF` (최고 보안 모드)** | **무손실 이미지 기반 `PDF`** | **`pypdfium2`** + **`pikepdf`** + `Pillow` | 전 페이지 스트리밍 **적응형 DPI(텍스트 250~300 DPI + 흑백 8-bit Grayscale / 스캔·사진 150~200 DPI 캡)** 렌더링 $\to$ 픽셀 직접 `(0, 0, 0)` 마스킹 $\to$ **무손실(FlateDecode + PNG Predictor) 이미지 XObject**만 담아 `pikepdf.Pdf.new()`로 완전히 새로운 빈 PDF 생성(원본 PDF 객체 일절 복사 금지) | 원본 PDF 숨김 레이어·수정 이력·공유 XObject 원천 제거 |
| **`DOCX` / `HWPX` / `XLSX`** | **원본 포맷 (삽입 이미지는 무손실 `PNG` 재인코딩 + `.rels`/`[Content_Types].xml`/`content.hpf` 갱신)** | `lxml` (BSD-3), `python-docx` (MIT), `openpyxl` (MIT), **`python-hwpx` (Apache-2.0)** | 공통 **Safe ZIP 스트리밍 레이어** + 안전 설정 `lxml`(`resolve_entities=False, no_network=True, huge_tree=False`) 직접 XML 파싱으로 본문·표·머리글·바닥글·각주·이중 텍스트상자(`<mc:AlternateContent>`)·`.rels` `mailto:`·숨김시트(`Hidden`/`VeryHidden`)·시트명·정의된 이름·수식·셀메모 치환 + 삽입 이미지 `source_id` 중복 제거 재귀 마스킹 + `docProps`·변경이력·주석·`PrvText`/`PrvImage` 소거 + `XLSX` `sharedStrings.xml` 재구성 및 `calcChain.xml` 제거 | **ZIP 파트·Content-Type 허용 목록 검증(`configs/allowlists.yaml`) 및 중복 ZIP 엔트리명(ZIP 스푸핑) 차단**: 미허용 ZIP 엔트리, 매크로(VBA), OLE 삽입 객체, 중첩 문서, 외부 관계(`TargetMode="External"`), 피벗 캐시, 미분류 Base64/바이너리 발견 시 `QUARANTINED` (또는 PDF 최고 보안 모드 변환 안내) |

### 6.2 7단계 독립 사후 검증 및 최종 승인 게이트 (Fail-Closed: V1~V7)

| 단계 | 명칭 | 구체적 검증 내용 | 실패 시 조치 |
| :--- | :--- | :--- | :--- |
| **V1** | **원본 대조** | 결과 파일의 추출 텍스트(`pypdfium2`·XML 파서) 및 ZIP 내부 허용 텍스트 파트 전체에서 최초 탐지된 PII 원문(메모리 내 임시 보유) 잔존 검색 | 1건 이상 시 `QUARANTINED` |
| **V2** | **구조·허용목록 검증** | ZIP 파트·Content-Type 허용 목록 대조, `pikepdf`로 PDF XMP·`docinfo`·첨부·JS·증분 이력·미참조 XObject 부재 검사, HWPX `PrvText/PrvImage` 부재, 이미지 EXIF/GPS/썸네일 0바이트 확인 | 미허용 객체·메타 잔존 시 `QUARANTINED` |
| **V3** | **독립 규칙 재탐지** | 최초 탐지와 다른 정규화 경로(모든 공백·구분자·특수문자 제거 스트림 + XML 엔티티 디코딩 스트림)에 대해 독립 정규식 재스캔 수행 | 신규 Tier-1 PII 발견 시 `QUARANTINED` |
| **V4** | **이중 픽셀 검증** | ① **인코딩 전 버퍼**: 모든 확정 `bbox`(회전 다각형은 래스터 마스크 내부 전체) $100\%$ 정확히 `(0, 0, 0)` 확인.<br>② **인코딩 후 재로드**: 무손실 출력(`PNG`/무손실 `TIFF`/Flate `PDF`)은 $100\%$ `(0, 0, 0)` 확인(**PDF는 재렌더링 안티앨리어싱 오탐 방지를 위해 `pikepdf`로 내장 무손실 이미지 XObject 스트림을 직접 디코딩해 1:1 픽셀 검증**); 사용자 선택 JPEG 호환 모드에 한해 경계 2px 제외 내부 `(0, 0, 0)` 및 전체 채널 오차 $\le 12$ 허용 검증 | 미커버 픽셀 존재 시 `QUARANTINED` |
| **V5** | **무결성 검증** | 포맷별 표준 파서(`pypdfium2`, `pikepdf`, `python-docx`, `openpyxl`, `python-hwpx`, `Pillow`)로 결과 파일을 다시 열어 구조 손상 없이 정상 열람 가능 여부 확인 | 열기 실패 시 `QUARANTINED` |
| **V6** | **독립 OCR·AI 재검사** | 마스킹된 결과 이미지·렌더링 PDF 페이지를 **다른 전처리 경로(해상도 스케일 변경 및 회전 보정 경로)** 로 재스캔해 최초 단계에서 누락된 신규 PII 유무 점검. `PERF-003/004` 지연 예산과 균형을 맞추기 위해 **최고 보안 모드·Tier-1 탐지 페이지는 전 페이지 스케일 변경 재스캔을 강제**하고, 일반 모드는 Phase 1 프로파일링 결과에 따라 비마스킹 잔여 영역 중심 또는 경량 스케일 재검증을 적용한다 *(동일 기반 OCR/NER 모델의 구조적 공통 한계는 문서화하고 고위험 문서는 수동 검수 병행)* | 신규 고위험 PII 발견 시 `QUARANTINED` 또는 `REVIEW_REQUIRED` |
| **V7** | **최종 출력 승인 게이트** | V1~V6 전항 `PASS` + 미해결 `REVIEW` 항목 $0$건 + `BLOCK` 플래그 $0$건 확인 시에만 스테이징 파일을 최종 출력 폴더로 원자적 이동 | 조건 미달 시 출력 절대 금지 |

---

## 7. 오프라인 보안, CPU 전용 강제 잠금 및 감사 리포트

### 7.1 AI·OCR·CV 연산 GPU 가속 0% 강제 정책
Windows 화면 합성(DWM)의 GPU 사용과 구분해 **"본 프로그램의 AI·OCR·CV 연산 경로에서 GPU 가속 0%"** 를 강제한다.

1. **패키지 격리**: `venv_deploy`에 순수 CPU `onnxruntime`만 설치(`torch`, `onnxruntime-gpu`, `onnxruntime-directml` 일절 미설치).
2. **환경변수 고정**: 모든 `import` 전 `CUDA_VISIBLE_DEVICES` (Windows `","`, Linux/macOS `""`), `OMP_WAIT_POLICY="PASSIVE"`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` 동시 제어.
3. **명시적 예외 검증 (`assert` 금지)**: `if session.get_providers() != ["CPUExecutionProvider"]: raise RuntimeError(...)`, `cv2.ocl.setUseOpenCL(False)`.

### 7.2 OS·런타임 네트워크 차단 및 서명 기반 무결성 검증
* **다중 오프라인 강제**:
  1. **OS 방화벽 규칙 (최종 차단 근거)**: `Inno Setup` 설치 시 실행 파일 및 Worker에 대한 Windows Firewall **아웃바운드 차단 규칙** 등록 옵션 제공.
  2. **런타임 Python 소켓 가드 (보조 방어선)**: Worker 프로세스 기동 시 Python 계층 `socket.socket`(`AF_INET`/`AF_INET6`) 생성 및 연결 시도를 무조건 차단하는 내부 가드 훅 활성화(소켓 비의존 전용 파이프/`SharedMemory` IPC 채택으로 로컬 통신 무충돌). *단, Python 훅은 네이티브 C++ 확장 DLL(`onnxruntime`, `OpenCV` 등)의 직접 Winsock(`ws2_32.dll`) 호출까지 막지 못하므로 단위·런타임 보조 방어선으로 규정하며, 네트워크 차단의 최종 근거는 OS 방화벽 차단 + 패킷 캡처 검증(`SEC-001`)으로 삼는다.*
  3. **원격 경로 차단**: 입력·출력 경로로 Windows UNC 네트워크 경로(`\\server\share`)나 URL 스킴 지정 차단.
  4. **패킷 모니터링 검증 (최종 검증 근거)**: 인터넷 연결 환경에서도 배포판 실행 시 외부 패킷 0건을 패킷 캡처로 검증.
* **서명된 매니페스트 무결성 (`manifest.json` + `manifest.sig`)**:
  * 해시 검증 대상: 모든 `.onnx` 모델, `tokenizer.json`, `anchors.npy`, `anchors_meta.json`, `policies.yaml`, `thresholds.yaml`, `regex_rules.yaml`, `allowlists.yaml`.
  * **Ed25519 디지털 서명 검증**(`cryptography`, Apache-2.0/BSD): 빌드 시 개인키로 서명한 `manifest.sig`를 앱 바이너리에 내장된 공개키로 검증한 뒤에만 리소스를 로드한다.
* **Worker 리소스 격리**: 파일당 실행 타임아웃(기본 60초/페이지), Windows Job Object(또는 Linux `rlimit`) 기반 프로세스 최대 메모리·CPU 시간 상한 강제.
* **악성 파일 방어**: ZIP Bomb(해제 총량 $200\text{ MB}$, 압축률 $100:1$, 엔트리 수 상한), **중복 ZIP 엔트리명(ZIP 스푸핑)**, Path Traversal(`..`), Decompression Bomb(`PIL.Image.MAX_IMAGE_PIXELS`), PDF JS·Office 매크로 실행 차단.

### 7.3 무-PII 감사 리포트 스키마 (`audit_report.json`)
파일명과 디렉터리 경로에도 개인정보가 포함될 수 있으므로, **디스크에 영구 저장되는 감사 리포트 및 오류 로그에는 원문 텍스트와 원본 파일명/경로를 절대 기록하지 않고** 익명 식별자(`file_id`)와 해시(`input_sha256`)만 남긴다. 단, 일괄 처리 시 사용자가 `QUARANTINED`·`REVIEW_REQUIRED` 파일을 즉시 식별할 수 있도록 **실행 중인 GUI 세션 메모리 내부에서만 `file_id` $\leftrightarrow$ 로컬 경로 매핑을 표시하며 앱 종료 시 즉시 소멸**한다 *(CLI 벤치마크 단계에서는 테스트 러너 메모리 내 `input_sha256` 매핑으로 추적)*.

```json
{
  "job_id": "job_20261208_0001",
  "app_version": "1.2.0",
  "policy_profile": "STANDARD",
  "execution_mode": "LOW_MEMORY",
  "file_id": "file_001",
  "input_sha256": "<sha256>",
  "output_sha256": "<sha256_or_null>",
  "final_status": "COMPLETED",
  "detected_counts_by_type": {"RRN": 2, "PERSON": 5, "BANK_ACCOUNT": 1},
  "review_counts": {"pending": 0, "approved_redact": 1, "approved_ignore": 0},
  "removed_hidden_items": ["PDF_XMP", "HWPX_PRVTEXT", "EXIF_GPS"],
  "validation_results": {"V1": "PASS", "V2": "PASS", "V3": "PASS", "V4": "PASS", "V5": "PASS", "V6": "PASS", "V7": "PASS"},
  "duration_ms": 1840,
  "peak_ram_mb": 642
}
```

---

## 8. RTX 4070 Super 기반 학습 · 동일 토크나이저 증류 · 청정 데이터 전략

### 8.1 가상환경 분리 및 버전 고정(SBOM)
* **공통 런타임**: **`Python 3.12` (Windows 64-bit)**로 `venv_train`과 `venv_deploy`를 통일한다.
* **`venv_train`**: `PyTorch (CUDA 12.x)`, `transformers`, `sentence-transformers`, `optimum`, `datasets`, `rapidfuzz`(MIT), `setuptools`(Python 3.12 구형 학습 스크립트 `distutils` 호환), `D-FINE` (Apache-2.0) 학습 코드베이스.
* **`venv_deploy`**: **PyTorch 미설치**, 해시 고정된 `requirements-deploy.lock`으로 빌드하며 `packaging/`에 CycloneDX 기반 **SBOM**과 **`THIRD_PARTY_LICENSES.txt`** 를 자동 생성·동봉한다.

### 8.2 실측 기반 단계적 학습, 조건부 증류 및 양자화 비교 실험
1. **Step 1 (네이티브 베이스라인 실측 및 Phase 2 분기 게이트)**: 학습 모델 0건(`규칙 필터 + RapidOCR + YuNet + zxing-cpp + 네이티브 E5`, 필요 시 선택 비교군 `urchade/gliner_multi-v2.1`)으로 Phase 1 평가셋의 정확도·검수율·CPU 시간·RAM을 실측하고, Phase 2 NLP 아키텍처(**경로 1: `KoELECTRA` 단일 Multi-Task 통합** vs **경로 2: `E5` 네이티브 고정 + `KoELECTRA` NER 단독** vs **경로 3: 원안 전체 학습**)를 확정한다.
2. **Step 2 (주력 경량 `KoELECTRA` 파인튜닝)**: `monologg/koelectra-small-v3-discriminator`(Apache-2.0)에 39 BIO 라벨(경로 1 채택 시 하드 네거티브 문맥 판별 + Tier-3 민감문장 6종 멀티태스크 헤드 통합)을 직접 파인튜닝(`bf16`, `max_len=256`)해 1차 목표 충족 여부를 검증한다. *(병행으로 `koelectra-base-v3` INT8 단일 모델의 CPU 속도 실측 가능)*
3. **Step 3 (조건부 교사 NER 및 동일 토크나이저 KL 증류)**: Step 2의 `small` 단독 모델이 `AI-002/007` 목표에 미달할 경우에만 `monologg/koelectra-base-v3-discriminator`(토크나이저·WordPiece 35,000 어휘 100% 동일)를 교사로 학습해 **토큰 단위 로짓 KL-Divergence 증류**를 수행하고 우세 모델을 채택한다.
4. **Step 4 (조건부 `E5` 대조 학습 및 임계값 보정)**: 경로 1(단일화)에서는 생략, 경로 2에서는 네이티브 `E5` 고정 + 전역/그룹 임계값(4~6개) 보정만 수행하며, 경로 3 채택 시에만 `dragonkue/multilingual-e5-small-ko-v2` 트랙 A/B 분리 대조 학습(동일 유형 배치 충돌 방지)을 수행한다.
5. **Step 5 (커스텀 시각 탐지 학습 — Phase 4 격리)**: `D-FINE-N`(Apache-2.0)으로 `LICENSE_PLATE`, `ID_CARD`, `STAMP`, `SIGNATURE` 4개 클래스를 청정 합성 데이터로 파인튜닝하고 FP32 ONNX로 내보낸 뒤, 독립 실사 평가셋 통과 클래스만 순차 활성화한다.
6. **Step 6 (양자화 4종 비교)**: `FP32` 기준선 대비 `QUInt8 Dynamic`, `QInt8 Dynamic`, `QInt8 + reduce_range=True`, `INT8 Static`의 유형별 Recall 손실($\le 0.5\%\text{p}$)과 구형 AVX2 PC 추론 속도를 비교해 최종 포맷 확정 후 (`E5` 유지 시 `anchors.npy` 재생성) `thresholds.yaml` 확정 및 `manifest.sig` 서명.

### 8.3 학습 데이터 라이선스 오염 차단 및 평가 데이터 규모
* **청정 데이터(Clean-Room Dataset) 원칙**: 베이스 모델이 Apache-2.0이라도 파인튜닝에 **비상업적(NC), 연구 전용, 또는 ShareAlike(SA) 외부 데이터셋**(일부 AI Hub 데이터셋, KLUE 원본 코퍼스 등)을 섞으면 상용 배포 시 권리 오염이 발생한다. 따라서 모든 학습 데이터는 **① Apache-2.0 `Qwen2.5-7B-Instruct`(4-bit, RTX 4070S 12GB 주력; 보조 `14B` Q4 오프로드)로 자체 생성한 합성 텍스트**, **② 자체 제작 문서·합성 스캔 렌더링·CC0 배경 합성 시각 이미지**, **③ 상업적 이용이 명시적으로 허용된 CC0 / MIT / Apache-2.0 / OFL(폰트) 공개 자료**로만 제한한다.
* **결정론적 라벨링 및 실전 OCR 노이즈 루프**:
  * **2단계 합성(LLM 템플릿 + 프로그래매틱 슬롯 주입)**: LLM이 직접 BIO 태그를 생성할 때 생기는 오프셋 오류를 차단하기 위해, LLM은 한국어 문서 템플릿(예: `{{PERSON_1}}`, `{{BANK_ACCOUNT_1}}` 슬롯 포함)과 하드 네거티브 문맥만 생성하고, **프로그래매틱 슬롯 주입기**가 정확한 문자 오프셋과 39 BIO 라벨을 100% 결정론적으로 생성한다.
  * **누수 차단 및 OCR 노이즈 파이프라인**: 모든 합성 원본 템플릿에 `source_id`를 부여해 그룹 분할(Train/Val/Test 완전 격리)하며, `Pillow`/`reportlab`(BSD) 등으로 실제 문서 이미지를 렌더링 $\to$ 저화질·기울기·블러 변형 $\to$ `RapidOCR` 실행 $\to$ `rapidfuzz`(MIT) 편집 거리 정렬로 정답 스팬을 투영한 실전 OCR 노이즈 데이터를 포함한다.
  * **시각 4종 청정 합성 파이프라인**: 한국형 번호판·가짜 신분증 템플릿·OFL/Apache 한글·한자 폰트 기반 인주 도장·베지어/자체 필기 서명을 생성해 CC0 배경·문서 이미지에 투시/조명 변형 합성하되, 최종 합격 여부는 반드시 독립 실사 촬영·스캔 평가셋으로 검증한다.
* **단계별 독립 시험 데이터 규모**:
  * **Phase 1 개발 통합 테스트**: 자체 제작 실제 양식 기반 문서 50건 + 사진 50건.
  * **v1.2 정식 출시 평가셋**: 합성 데이터와 완전 분리된 독립 평가셋으로, **일반 PII 유형별 최소 300건 이상**, **Tier-1 고위험 유형은 1,000~3,000건 이상의 독립 샘플 및 경계 조건(OCR 오독·줄바꿈·부분 마스킹)** 을 확보한다.
  * **보안·적대적 테스트셋**: 숨김 시트·`PrvText` 잔존·ZIP Bomb·손상 PDF·JPEG 재인코딩·강제 종료 시나리오 전용 테스트 스위트를 별도 구축한다.

---

## 9. 개발 로드맵, 정량적 품질 게이트 및 상용 라이선스 매트릭스

### 9.1 개발 로드맵 (Phase 0 ~ 6)

| 단계 | 핵심 목표 | 완료 조건 (Exit Criteria) |
| :--- | :--- | :--- |
| **Phase 0** | 명세·보안·라이선스 계약 확정 (**안 A 시작**) | Python 3.12 `venv_train`/`venv_deploy` 분리, PII 19+6+6 정책표, **Interval 기반 `Document IR` + `GeometryStore`**, 위협 모델, CPU-Only + 소켓 가드 + Ed25519 서명 + SBOM 라이선스 자동 검사기 + 적대적 테스트 픽스처 |
| **Phase 1** | **E2E 네이티브 최소 파이프라인 및 정량 실측** | **학습 모델 0건 네이티브 베이스라인**(`규칙 필터 + RapidOCR(PP-OCRv5_mobile) + YuNet + zxing-cpp + 네이티브 E5`, 선택 비교군 `urchade/gliner_multi-v2.1`), `PDF`(`pypdfium2`+`pikepdf` 신규 조립·화이트리스트 정제·적응형 DPI) + `JPG/PNG`(무손실 출력), `subprocess` Worker + 전용 상속 익명 파이프/Win32 Named Pipe(`stdout` 제어 금지) + `SharedMemory` + Windows Job Object, `ContextEvidence` 추상화, V1~V7 게이트, **자체 문서 50건+사진 50건 정확도·검수율·CPU 시간·RAM 실측 리포트 및 Phase 2 아키텍처 분기 확정** |
| **Phase 2** | 실측 기반 한국어 AI 최소 학습·최적화 | 청정 2단계 합성 데이터(`Qwen2.5-7B` 4-bit 템플릿 + 프로그래매틱 슬롯 + 실전 OCR 노이즈 루프) + 독립 평가셋 구축, Phase 1 실측에 따른 **단일 Multi-Task `KoELECTRA` vs `E5` 네이티브 고정** 실행 및 조건부 KL 증류, 양자화 4종 비교 및 임계값 캘리브레이션 |
| **Phase 3** | 멀티포맷 확장 | 공통 Safe ZIP 스트리밍 엔진 + `allowlists.yaml`(중복 엔트리 스푸핑 차단), 안전 `lxml` 기반 `DOCX`·`HWPX`·`XLSX` 파서·타깃 소거기 + `TIFF` 멀티프레임 + 삽입 이미지 무손실 재귀 처리 |
| **Phase 4** | 커스텀 시각 4종·CPU 최적화 | `D-FINE-N`(Apache-2.0) 커스텀 시각 4종(`LICENSE_PLATE`, `ID_CARD`, `STAMP`, `SIGNATURE`) 청정 합성 학습 + 독립 실사 검증 통과 클래스 순차 활성화, 표준/저메모리 모드 및 스레드($W \times T$) 튜닝 |
| **Phase 5** | GUI·패키징·실장 검증 | `CustomTkinter` + Win32 `WM_DROPFILES`(`ctypes` 직접 후킹, 외부 DnD 패키지 0개) 일괄 처리 + 인메모리 수동 검수 UI(수동 박스 추가·세션 내 `file_id` 경로 매핑) + 무-PII 감사 리포트 + 라이선스 고지 화면, `PyInstaller --onedir` + `Inno Setup`(VC++ 런타임·방화벽 규칙·SBOM), **실제 AVX2 저사양 오프라인 PC 실측 테스트** |
| **Phase 6** | 선택적 확장 | 구형 `HWP` 바이너리 지원, 선택 설치형 로컬 LLM 플러그인(Apache-2.0 `Qwen2.5-3B` 등), 추가 도메인 PII 유형 |

### 9.2 정량적 품질 게이트 (보안·라이선스 Hard Gate / AI 출시 최소 합격선 / 최적화 KPI)

#### A. 보안·무결성·라이선스 출시 차단 게이트 (Hard Pass / Fail)
| ID | 검증 항목 | 합격 기준 |
| :--- | :--- | :--- |
| **SEC-001** | 외부 네트워크 통신 | **0건** (오프라인 신규 설치 + 인터넷 연결 상태 패킷 캡처 0건) |
| **SEC-002** | AI·OCR·CV 연산 GPU 가속 | **0건** (Provider 예외 검증 + GPU 연산 0%) |
| **SEC-003** | 탐지된 PII의 결과 파일 잔존 | **0건** (V1·V4 전건 통과) |
| **SEC-004** | 미검증·예외·미승인 파일 자동 반출 | **0건** (V7 최종 승인 게이트 통과 파일만 출력) |
| **SEC-005** | 감사 로그·리포트 내 PII 원문·파일명 | **0건** |
| **SEC-006** | 지원 범위 숨김 데이터 및 허용목록 검증 | 지원 포맷 테스트셋 전건 통과 |
| **SEC-007** | 강제 종료(`SIGKILL`) 후 평문 잔존 데이터 | **0건** (인메모리 IPC + 암호화 임시저장 + 기동 스윕 검증) |
| **SEC-008** | 모델·설정·매니페스트 위변조 차단 | Ed25519 서명 불일치 시 로딩 $100\%$ 차단 |
| **SEC-009** | 악성 입력 파일 차단 | ZIP Bomb, Path Traversal, Decompression Bomb, 매크로/JS $100\%$ 차단 |
| **PKG-001** | 배포판 내 PyTorch·CUDA 종속성 | **0개** |
| **PKG-003** | **라이선스 오염(AGPL·비예외 GPL·CC BY-SA·NC)** | **0개** (SBOM·모델 카드·데이터 출처 자동 검사 전건 통과) |
| **QA-001** | 마스킹 결과 파일 정상 열람 | 지원 포맷 전건 통과 |

#### B. AI 정확도 출시 최소 합격선 (Release Gate) 및 최적화 KPI
| ID | 측정 항목 | v1.2 정식 출시 최소 합격선 (Blocker) | 최적화 목표 KPI |
| :--- | :--- | :--- | :--- |
| **AI-001** | Tier-1 고위험 정형 PII Recall | **$\ge 99.5\%$** | $\ge 99.9\%$ |
| **AI-002** | Tier-2 문맥 기반 PII Recall | **$\ge 95.0\%$** | $\ge 98.0\%$ |
| **AI-003** | Tier-2 문맥 기반 PII Precision | **$\ge 90.0\%$** | $\ge 95.0\%$ |
| **AI-004** | 양자화 후 유형별 Recall 손실 | **$\le 0.5\%\text{p}$** | $\le 0.2\%\text{p}$ |
| **AI-005** | Tier-3 서술형 민감문장 Recall / Precision | **$\ge 85.0\%$ / $\ge 80.0\%$** | $\ge 92.0\%$ / $\ge 88.0\%$ |
| **AI-006** | OCR 오류 포함 PII Recall | **$\ge 92.0\%$** | $\ge 96.0\%$ |
| **AI-007** | 유형별 최저 Recall 하한 (Floor) | **Tier-1 $\ge 98.5\%$, Tier-2 $\ge 88.0\%$** | Tier-1 $\ge 99.5\%$, Tier-2 $\ge 94.0\%$ |
| **AI-008** | 문서 단위 개인정보 누락률 | **$\le 2.0\%$** (고위험 Tier-1 문서 누락률 $\le 0.5\%$) | $\le 0.5\%$ |
| **CV-001** | 얼굴·차량번호판 탐지 Recall | **$\ge 97.0\%$** | $\ge 99.0\%$ |
| **CV-002** | 신분증·도장·서명·QR 탐지 Recall | **활성화 클래스별 $\ge 95.0\%$** | $\ge 98.0\%$ |
| **QA-002** | 수동 검수 요청률 (표준 모드) | **$\le 15\%$** (사용성 확보) | $\le 5\%$ |
| **QA-003** | 일반 보안 모드 원본 서식 보존율 | **$\ge 95\%$** | $\ge 98\%$ |
| **PERF-001** | 표준 모드 피크 RAM | **$\le 2.0\text{ GB}$** | $\le 1.1\text{ GB}$ |
| **PERF-002** | 저메모리 모드 피크 RAM | **$\le 1.0\text{ GB}$** | $\le 700\text{ MB}$ |
| **PERF-003** | 평균 처리 속도 (디지털 A4 / 스캔 A4) | **표준 모드(V6 경량/잔여 영역)**: $\le 1.0\text{s}$ / $\le 5.0\text{s}$<br>**최고 보안 모드(V6 전페이지 2차 OCR)**: 스캔 A4 $\le 8.0\text{s}$ | **표준**: $\le 255\text{ms}$ / $\le 1.9\text{s}$<br>**최고 보안**: 스캔 A4 $\le 4.0\text{s}$ |
| **PERF-004** | P95 처리 지연 시간 (복잡 문서·고해상도) | **표준 모드**: $\le 3.0\text{s}$ / $\le 12.0\text{s}$<br>**최고 보안 모드**: 스캔 A4 $\le 18.0\text{s}$ | **표준**: $\le 1.0\text{s}$ / $\le 4.5\text{s}$<br>**최고 보안**: 스캔 A4 $\le 8.5\text{s}$ |
| **PKG-002** | 배포판 용량 (`PP-OCRv5_mobile` 등 모델 포함) | **$\le 800\text{ MB}$** | $420\text{--}550\text{ MB}$ *(경로 1 시 $300\text{ MB}$대)* |

### 9.3 전체 스택 상용 라이선스 준수 매트릭스 및 고지 의무

v1.2 스택의 모든 구성 요소는 **폐쇄형 상용 배포 및 모델 파인튜닝 후 재배포가 가능한 라이선스**로 검증·통일되었다.

| 영역 | 구성 요소 | 라이선스 | 상용·비공개 배포 | 필수 준수 의무 |
| :--- | :--- | :--- | :--- | :--- |
| **교사·학생 NER** | `monologg/koelectra-base-v3` / `small-v3` | **Apache-2.0** | 가능 | 저작권·라이선스 전문 및 파인튜닝 변경 고지 (`NOTICE`) |
| **의미 임베딩** | `dragonkue/multilingual-e5-small-ko-v2` | **Apache-2.0** *(원본 MIT)* | 가능 | 저작권·라이선스 고지 및 변경 사항 기재 |
| **한국어 OCR** | `RapidOCR` + `PP-OCRv5_mobile` ONNX | **Apache-2.0** | 가능 | 저작권·라이선스 고지 (`mobile` 경량 모델 고정) |
| **얼굴 탐지** | `OpenCV YuNet` (`face_detection_yunet`) | **MIT** | 가능 | 저작권·라이선스 고지 |
| **커스텀 시각 탐지** | `D-FINE-N` *(대안: `YOLOX-Nano` / `RT-DETR`)* | **Apache-2.0** | 가능 | 저작권·라이선스 고지 및 파인튜닝 변경 고지 |
| **QR·바코드** | `zxing-cpp`, `opencv-python-headless` | **Apache-2.0** | 가능 | 저작권·라이선스 고지 |
| **PDF 엔진** | `pypdfium2` + `pikepdf` | **Apache-2.0 / BSD-3** + **MPL-2.0** | 가능 | `pikepdf` 라이브러리 자체 수정 시에만 해당 파일 공개 의무(앱 소스 비공개 유지 가능), 고지문 동봉 |
| **Office·한글·이미지** | `python-docx`, `openpyxl`, `python-hwpx`, `lxml`, `Pillow` | **MIT / Apache-2.0 (`python-hwpx`) / BSD-3 / MIT-CMU** | 가능 | 저작권·라이선스 고지 및 `python-hwpx` `NOTICE` 동봉 |
| **추론·토크나이저·보안** | `onnxruntime`, `tokenizers`, `numpy`, `Pydantic`, `cryptography` | **MIT / Apache-2.0 / BSD** | 가능 | 저작권·라이선스 고지 |
| **GUI·패키징** | `CustomTkinter`, Win32 `WM_DROPFILES`(`ctypes` 내장), `PyInstaller`, `Inno Setup` | **MIT / GPL-2.0(부트로더 예외) / Modified BSD** | 가능 | `TkinterDnD2` 배제(외부 DnD 의존성 0개); `PyInstaller` 부트로더 미수정 시 상용 비공개 패키징 허용, 고지문 동봉 |
| **학습·벤치마크 보조** *(개발 PC 전용)* | `Qwen2.5-7B / 14B-Instruct`, `urchade/gliner_multi-v2.1`*(선택 비교)*, `rapidfuzz`, `reportlab` | **Apache-2.0 / MIT / BSD** | 가능 | 개발 PC(`venv_train`) 및 벤치마크 전용(배포판 미포함); `gliner_multi` v0(`CC-BY-NC-4.0`) 사용 금지, `v2.1` 고정 |

> **상용 출시 전 최종 라이선스 체크리스트**
> 1. 빌드 파이프라인에서 `pip-licenses` 또는 CycloneDX SBOM을 자동 생성해 **AGPL / 비예외 GPL / CC BY-SA / NC** 전이 의존성(transitive dependency)이 0건인지 검사한다(`PKG-003`).
> 2. 설치 디렉터리 최상단과 앱 내 `정보(About)` 화면에 **`THIRD_PARTY_LICENSES.txt`** (원저작권, 라이선스 전문, 파인튜닝 모델 변경 고지)를 반드시 포함한다.
> 3. 실제 유료 상용 출시 직전에는 최종 `requirements-deploy.lock`과 모델·데이터 출처 명세를 기준으로 법률 검토를 한 번 더 거친다.