# KoMask (`korean-pii-redactor-komask`) — Offline CPU-Only Korean PII Detection & Redaction

> [한국어 안내](#-한국어-안내) | [English Overview](#-english-overview)  
> Author / Repo: **[ChungRyeung/korean-pii-redactor-komask](https://github.com/ChungRyeung/korean-pii-redactor-komask)** · License: **[Apache-2.0](./LICENSE)**

---

## 🇰🇷 한국어 안내

**KoMask**(`korean-pii-redactor-komask`)는 외부 네트워크 전송이나 GPU 없이 **일반 PC의 CPU만으로 100% 오프라인 동작하는 한국어 개인정보(PII) 탐지·비가역 마스킹 엔진 및 모델 학습 파이프라인**입니다.

### 핵심 설계 원칙
- **100% 오프라인 · 순수 CPU 배포 (`PKG-001` / `SEC-001~002`)**: 배포 런타임(`venv_deploy`)에 PyTorch·CUDA·GPU Provider를 일절 포함하지 않으며, 모든 ONNX 모델은 `CPUExecutionProvider`를 강제 검증합니다.
- **라이선스 청정성 (`PKG-003`)**: 배포·학습 전 구간에서 AGPL, 비예외 GPL, CC-BY-SA, 비상업(NC) 모델·패키지·데이터셋을 배제했습니다(46/46 배포 패키지 자동 라이선스 게이트 통과).
- **비가역 마스킹 & Fail-Closed V1~V7 검증**: PDF는 PII 탐지 페이지를 래스터화 + `pikepdf` 페이지 딕셔너리 화이트리스트 정제로 숨김 텍스트/메타데이터를 제거하고, 이미지는 EXIF/ICC 제거 + 픽셀 완전 소거 후 **V1~V7 7단계 자동 검증**을 통과해야만 최종 출력합니다.
- **무-PII 감사 리포트 (`SEC-005`) & Ed25519 무결성 서명**: 디스크에 저장되는 `audit_report.json`에는 파일명·경로·탐지 원문을 일절 기록하지 않으며, 모든 ONNX 모델과 YAML 정책 파일은 Ed25519 서명(`models/manifest.sig`)으로 위변조를 검증합니다.

### 아키텍처 파이프라인

```mermaid
flowchart LR
    A["PDF / JPG / PNG / TIFF"] --> B["Pass 1: 파싱 · 시각 탐지\n(pypdfium2 · RapidOCR PP-OCRv5 · YuNet · zxing-cpp · D-FINE-N)"]
    B --> C["중앙 구간 정규화기\n(SpanMapping · GeometryStore)"]
    C --> D["Pass 2: 다층 NLP 탐지\n(ko_rules 체크섬 · 사전 · KoELECTRA-small INT8 NER)"]
    D --> E["문맥 검증 & 정책 엔진\n(E5-small-ko-v2 Track A/B · 6단계 Fail-Closed)"]
    E --> F["비가역 리댁션\n(PDF 하이브리드 래스터화 · 이미지 EXIF 제거)"]
    F --> G["V1~V7 사후 검증 게이트\n(잔존 텍스트 0건 · V4 XObject 1:1 검사)"]
    G --> H["마스킹 파일 + 무-PII 감사 리포트"]
```

### 포함 모델 스택 (총 176.06 MiB · 동시 로드 Peak RAM 685 MB)

| 역할 | 모델 | 포맷 / 용량 | CPU 속도 (4T) | 라이선스 |
| :--- | :--- | :--- | ---: | :---: |
| 한국어 OCR | `RapidOCR (PP-OCRv5_mobile)` | ONNX FP32 (17.5 MiB) | ~0.6~0.8s/장 | Apache-2.0 |
| 한국어 19종 NER *(자체 KL 증류)* | **[`chungryeung/korean-pii-koelectra-small-ner-komask`](https://huggingface.co/chungryeung/korean-pii-koelectra-small-ner-komask)** | **QInt8 ONNX (13.9 MiB)** | **2.39 ms/문장** | **Apache-2.0** |
| 시각 PII 4종 *(자체 파인튜닝)* | **[`chungryeung/korean-pii-dfine-n-vision-komask`](https://huggingface.co/chungryeung/korean-pii-dfine-n-vision-komask)** | **FP32 ONNX (14.6 MiB)** | **56.2 ms/장** | **Apache-2.0** |
| 문맥·서술형 민감정보 검증 | `multilingual-e5-small-ko-v2` | QUInt8 ONNX (112.7 MiB) | ~8 ms/배치 | Apache-2.0 |
| 얼굴 탐지 / QR 디코딩 | OpenCV `YuNet` / `zxing-cpp` | ONNX (0.22 MiB) / Native | ~20 ms/장 | MIT / Apache-2.0 |

### 전·후 실측 성능 비교 (네이티브 베이스라인 vs 풀 파인튜닝 스택)

100% 오프라인 순수 CPU 배포 환경(`venv_deploy`, Ed25519 서명 검증 활성)에서 미관측 OOD 평가셋(텍스트 7,900건 + PDF 50건 + 이미지 50건 + 시각 PII 4종 400장)을 실측한 결과입니다.

| 지표 / 품질 게이트 | Phase 1 (무학습 네이티브) | Phase 2 (`+ KoELECTRA INT8`) | Stage 4 풀 스택 (`+ D-FINE-N FP32`) |
|---|---:|---:|---:|
| **Tier-1 Recall / Precision** (`AI-001 ≥ 99.5%`) | 100.00% / 99.88% | 100.00% / 99.88% | **100.00% / 99.88%** |
| **Tier-2 전체 Recall / Precision** (`AI-002 ≥ 95%`) | 84.47% / 100.00% | 99.53% / 95.41% | **99.53% / 95.41%** |
| └ **비정형 자유 텍스트 Recall** (725스팬) | **0.00%** | **97.79%** | **97.79%** |
| **Tier-3 서술형 6종 Recall / Precision** | 97.33% / 100.0% | 97.33% / 100.0% | **97.33% / 100.0%** |
| **수동 검수율** (`QA-002 ≤ 15%`) | 13.58% | 12.60% | **12.60%** |
| **시각 PII 4종 OOD Recall / Precision** (400장) | **0.00%** / — | 0.00% / — | **98.82% / 99.21%** *(하드 네거티브 FP 0/80)* |
| └ E2E 실제 픽셀 마스킹률 (`도장/서명/신분증/번호판`) | 0% / 0.01% / 6.3% / 31.9% | — | **100% / 100% / 100% / 99.5%** |
| **PDF 50건 V1~V7 / 평균 시간** | 50/50 · 118.6 ms | 50/50 · 124.8 ms | **50/50 · 127.6 ms** |
| **이미지 50건 V1~V7 / 평균 시간** | 50/50 · 763.0 ms | 50/50 · 739.9 ms | **50/50 · 819.6 ms** (`qr_clean 5/5`) |
| **단독 프로세스 Peak RAM** | 632 MB | 659 MB | **685 MB** (+53 MB) |
| **단위·통합 테스트 / 라이선스 게이트** | 23/23 · 46/46 | 28/28 · 46/46 | **30/30 · 46/46 PASS** |

### 빠른 시작 (Quickstart)

#### 1) 순수 CPU 배포 환경 설치 및 CLI 실행 (`venv_deploy`)
```powershell
python -m venv venv_deploy
.\venv_deploy\Scripts\pip.exe install -r requirements-deploy.txt -r requirements-dev.txt

# OCR·YuNet·KoMask NER(14.6MB)·D-FINE-N(14.6MB) ONNX 자동 다운로드 및 Ed25519 매니페스트 서명
.\venv_deploy\Scripts\python.exe scripts\stage_models.py

# 단일 파일 또는 폴더 일괄 비식별화 실행 (권장: -m 모듈 실행; 직접 스크립트 실행도 지원)
.\venv_deploy\Scripts\python.exe -m apps.cli.main sample.pdf -o .\masked_out --profile STANDARD --verify-manifest --audit-out .\masked_out\audit_report.json

# 단위·통합 테스트 및 라이선스/CPU-Only 게이트 검증
.\venv_deploy\Scripts\python.exe -m pytest -v tests\
.\venv_deploy\Scripts\python.exe scripts\check_licenses.py
```

#### 2) 모델 파인튜닝 및 재현 (`venv_train`, 선택 사항 — GPU 권장)
```powershell
python -m venv venv_train
.\venv_train\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\venv_train\Scripts\pip.exe install -r requirements-train.txt

# Stage 1~2: 한국어 39-BIO NER 데이터 생성 → KoELECTRA 학습/KL 증류 → ONNX 4종 양자화
.\venv_train\Scripts\python.exe training\ner\build_ner_dataset.py
.\venv_train\Scripts\python.exe training\ner\train_koelectra.py --model-id monologg/koelectra-base-v3-discriminator --output-dir training\checkpoints\koelectra_base_ner --epochs 5
.\venv_train\Scripts\python.exe training\ner\train_koelectra.py --model-id monologg/koelectra-small-v3-discriminator --teacher-dir training\checkpoints\koelectra_base_ner --output-dir training\checkpoints\koelectra_small_kd_ner --epochs 8 --lr 1.5e-4
.\venv_train\Scripts\python.exe training\ner\export_and_quantize_ner.py --checkpoint-dir training\checkpoints\koelectra_small_kd_ner

# Stage 4: 시각 PII 4종 데이터 생성 → D-FINE-N 학습 → FP32 ONNX 변환
.\venv_train\Scripts\python.exe training\vision_dfine\build_vision_dataset.py
.\venv_train\Scripts\python.exe training\vision_dfine\train_dfine.py --epochs 24
.\venv_train\Scripts\python.exe training\vision_dfine\export_dfine_onnx.py
```

#### 3) Hugging Face Hub 모델 배포 패키지 생성 및 업로드
```powershell
.\venv_train\Scripts\python.exe scripts\publish_to_hf.py --namespace chungryeung --dry-run
.\venv_train\Scripts\python.exe scripts\publish_to_hf.py --namespace chungryeung
```

### ⚠️ 한계점 및 유의사항 (Limitations)
1. **클린룸 합성 학습 데이터 도메인 갭**: 파인튜닝된 `KoELECTRA-small NER`과 `D-FINE-N`은 실제 개인정보 보호와 라이선스 청정성 확보를 위해 100% 가상 합성 데이터(및 `RapidOCR` 노이즈)로 학습되었습니다. 실제 사내 스캔 문서, 스마트폰 촬영 신분증(홀로그램 빛 반사·복잡한 배경), 실제 도로·블랙박스 번호판, 다양한 실필기 서명에서는 도메인 갭이 발생할 수 있으므로 **운영 도입 전 자체 실문서·실사 검증셋 평가 및 필요 시 추가 파인튜닝이 필수**입니다.
2. **한국어·한국 서식 특화**: 한국 법령 기준 19종 텍스트 PII 및 한국 도장·서명·주민등록증·운전면허증·여권·7종 번호판에 특화되어 있으며 해외 문서·비한국어 문서는 지원 범위 밖입니다.
3. **법적 준수 보증 부재**: 본 엔진은 개인정보 유출 방지 보조 도구이며, 단독 실행만으로 개인정보보호법(PIPA)·GDPR 등 법적 준수를 100% 보증하지 않습니다(`REVIEW` 항목 수동 검수 필수).

---

## 🌐 English Overview

**KoMask** (`korean-pii-redactor-komask`) is a 100% offline, CPU-only Korean PII detection and irreversible redaction system designed for zero PyTorch/CUDA runtime dependencies (`PKG-001`), zero copyleft/non-commercial license contamination (`PKG-003`), Fail-Closed V1–V7 post-redaction verification, and zero-PII audit logging.

- **NER Model (Hugging Face)**: [`chungryeung/korean-pii-koelectra-small-ner-komask`](https://huggingface.co/chungryeung/korean-pii-koelectra-small-ner-komask) (Apache-2.0, 14.6 MB QInt8 ONNX + Safetensors)
- **Visual 4-Class Model (Hugging Face)**: [`chungryeung/korean-pii-dfine-n-vision-komask`](https://huggingface.co/chungryeung/korean-pii-dfine-n-vision-komask) (Apache-2.0, 15.4 MB FP32 ONNX + Safetensors)

### Repository Structure
```text
├── apps/cli/                 # Offline batch/single-file CLI runner
├── configs/                  # YAML policies, thresholds, E5 anchors, PDF allowlists
├── core/
│   ├── document_ir/          # Interval SpanMapping + float32 GeometryStore + DocumentIR
│   ├── orchestrator/         # State machine pipeline + Win32 Named Pipe & Job Object IPC
│   ├── policy/               # Model-agnostic 6-tier Fail-Closed decision engine
│   └── security/             # CPU-Only guard, socket guard, Ed25519 manifest, AES-256-GCM ephemeral
├── detectors/
│   ├── regex/                # Korean 19-entity checksum & structural rules (ko_rules.py)
│   ├── dictionary/           # Label/title-anchored dictionary detector
│   ├── ner/                  # Pure-CPU KoELECTRA-small INT8 sliding-window ONNX NER
│   ├── semantic/             # Native E5-small-ko-v2 Track A/B semantic verifier
│   ├── ocr/                  # RapidOCR (PP-OCRv5_mobile) CPU detector with auto-rotation
│   └── vision/               # OpenCV YuNet (FACE), zxing-cpp (QR), D-FINE-N (4-Class Visual PII)
├── parsers/                  # Central interval normalizer, PDF parser, canonical image loader
├── redactors/                # Irreversible PDF hybrid/raster & lossless image redactors
├── validators/               # V1~V7 Fail-Closed post-redaction verification gate
├── training/                 # Isolated GPU training pipelines (KoELECTRA KD & D-FINE-N)
├── scripts/                  # Model staging, Ed25519 signing, license audit, benchmarks, HF publisher
└── tests/                    # 30 unit, security, NER, vision, and E2E regression tests
```

### License, Mandatory Attribution & References
- **License**: **Apache License 2.0** ([LICENSE](./LICENSE) · [NOTICE](./NOTICE)).
- **Attribution Requirement (Apache-2.0 Section 4(c)–(d))**: 본 프로젝트 코드·모델 가중치 또는 파생 저작물을 사용·재배포할 때는 반드시 `LICENSE`와 `NOTICE` 파일을 함께 유지하고 **`ChungRyeung (KoMask)`** 출처를 표기해야 합니다. (Commercial & derivative use is permitted provided that you retain `LICENSE` and `NOTICE` and clearly attribute `ChungRyeung (KoMask)`.)
- **Key Upstream References**:
  - **KoELECTRA**: Park, J. (2020), [monologg/KoELECTRA](https://github.com/monologg/KoELECTRA) (`koelectra-small-v3-discriminator`, `koelectra-base-v3-discriminator`, Apache-2.0) · Clark et al. (ICLR 2020), *ELECTRA* ([arXiv:2003.10555](https://arxiv.org/abs/2003.10555))
  - **D-FINE**: Peng et al. (ICLR 2025), *D-FINE* ([arXiv:2410.13842](https://arxiv.org/abs/2410.13842) · [Peterande/D-FINE](https://github.com/Peterande/D-FINE) · `ustc-community/dfine-nano-coco`, Apache-2.0) · Zhao et al. (CVPR 2024), *RT-DETR* ([arXiv:2304.08069](https://arxiv.org/abs/2304.08069))
  - **multilingual-e5-small-ko-v2**: [`dragonkue/multilingual-e5-small-ko-v2`](https://huggingface.co/dragonkue/multilingual-e5-small-ko-v2) (Apache-2.0)
  - **RapidOCR / PP-OCRv5_mobile**: [RapidAI/RapidOCR](https://github.com/RapidAI/RapidOCR) (Apache-2.0)
  - **OpenCV YuNet & zxing-cpp**: [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo) (MIT) · [zxing-cpp/zxing-cpp](https://github.com/zxing-cpp/zxing-cpp) (Apache-2.0)
