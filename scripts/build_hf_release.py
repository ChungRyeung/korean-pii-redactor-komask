"""Build Clean, Plug-and-Play Hugging Face Hub Release Packages for LocalPII Models.

Generates two self-contained, Apache-2.0 Hugging Face Hub repositories under release/huggingface/:
  1. korean-pii-koelectra-small-ner-komask/
     - Standard Transformers Safetensors checkpoint (ElectraForTokenClassification, 39 BIO labels)
     - Sanitized tokenizer_config.json + tokenizer.json + vocab.txt + special_tokens_map.json
     - Pure-CPU ONNX exports: onnx/model_int8.onnx (14.6 MB QInt8) & onnx/model_fp32.onnx (56.5 MB)
     - Standalone zero-PyTorch inference_onnx.py + Model Card README.md + LICENSE + NOTICE
  2. korean-pii-dfine-n-vision-komask/
     - Standard Transformers Safetensors checkpoint (DFineForObjectDetection, 4 visual PII classes)
     - preprocessor_config.json (RTDetrImageProcessor, 640x640, do_normalize=False)
     - Pure-CPU FP32 ONNX export: onnx/model.onnx (15.4 MB)
     - Standalone zero-PyTorch inference_onnx.py + Model Card README.md + LICENSE + NOTICE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

APACHE_2_0_LICENSE = """                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form.

      "Work" shall mean the work of authorship made available under the
      License.

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work.

      "Contribution" shall mean any work of authorship submitted to the
      Licensor for inclusion in the Work.

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      patent license to make, have made, use, offer to sell, sell, import,
      and otherwise transfer the Work.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:
      (a) You must give any other recipients of the Work or Derivative
          Works a copy of this License; and
      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and
      (c) You must retain all copyright, patent, trademark, and
          attribution notices from the Source form of the Work; and
      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work on an "AS IS"
      BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
      or implied.

   8. Limitation of Liability. In no event and under no legal theory shall
      any Contributor be liable to You for damages arising out of this
      License or out of the use or inability to use the Work.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer
      warranty or indemnity obligations consistent with this License.

   END OF TERMS AND CONDITIONS
"""

NER_STANDALONE_INFERENCE_PY = '''"""Standalone Pure-CPU ONNX Inference for LocalPII KoELECTRA-small Korean PII NER.

Dependencies (zero PyTorch required):
    pip install onnxruntime tokenizers numpy

CLI Example:
    python inference_onnx.py --text "어제 회의에서 박지훈이 서초동 래미안 102동 504호로 서류를 보냈다."
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

_LONG_JOSA_RE = re.compile(
    r"(?:한테서|한테는|한테도|한테|에게서|에게는|에게도|에게|께서|에서|으로|로부터|부터|까지|처럼|보다|이랑은|이랑도|이랑|랑은|랑도|하고|보고|더러|조차|마저|밖에|같이|만큼|입니다|이에요|예요|이야|이라서|이라고|이라는|이라며|이나|이든|이든지|이죠|이네|이구나|이군요|이네요|이잖아|이거든요)$"
)
_SHORT_JOSA_RE = re.compile(r"(?:은|는|이|가|을|를|의|와|과|도|만|로|랑|께|야|아|나|든|죠|네)$")
_COMPOUND_SURNAMES = ("남궁", "선우", "제갈", "황보", "사공", "독고", "서문")
_PUNCT_STRIP = " ,.;:{}<>\\"'·•"


@dataclass
class PIIEntity:
    entity_type: str
    text: str
    start: int
    end: int
    score: float


def _softmax(x: np.ndarray) -> np.ndarray:
    s = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(s)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-12)


class KoreanPIINEROnnx:
    """Sliding-window (256/224) pure-CPU ONNX Runtime Korean PII NER detector."""

    def __init__(
        self,
        model_dir: str | Path = ".",
        *,
        onnx_file: str = "onnx/model_int8.onnx",
        num_threads: int = 4,
        max_length: int = 256,
        stride: int = 224,
        min_score: float = 0.55,
    ) -> None:
        base = Path(model_dir)
        model_path = base / onnx_file
        tok_path = base / "tokenizer.json"
        lbl_path = base / "label_map.json"

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.cls_id = self.tokenizer.token_to_id("[CLS]") or 2
        self.sep_id = self.tokenizer.token_to_id("[SEP]") or 3
        self.pad_id = self.tokenizer.token_to_id("[PAD]") or 0

        raw_map = json.loads(lbl_path.read_text(encoding="utf-8"))
        self.id2label = {int(k): str(v) for k, v in raw_map.items()}
        self.max_length = max_length
        self.stride = stride
        self.min_score = min_score

    def _run_batch(self, windows: list[list[int]]) -> list[np.ndarray]:
        max_len = max(len(w) for w in windows)
        bsz = len(windows)
        ids = np.full((bsz, max_len), self.pad_id, dtype=np.int64)
        mask = np.zeros((bsz, max_len), dtype=np.int64)
        ttype = np.zeros((bsz, max_len), dtype=np.int64)
        for r, w in enumerate(windows):
            ids[r, : len(w)] = w
            mask[r, : len(w)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = ttype
        out = self.session.run(None, feed)[0]
        return [out[r, : len(windows[r]), :] for r in range(bsz)]

    def predict(self, text: str) -> list[PIIEntity]:
        if not text or not text.strip():
            return []
        enc = self.tokenizer.encode(text, add_special_tokens=False)
        full_ids, full_offsets = enc.ids, enc.offsets
        n_toks = len(full_ids)
        if n_toks == 0:
            return []

        content_max = self.max_length - 2
        content_stride = min(self.stride, content_max)
        starts, windows = [], []
        pos = 0
        while pos < n_toks:
            end = min(n_toks, pos + content_max)
            starts.append(pos)
            windows.append([self.cls_id] + full_ids[pos:end] + [self.sep_id])
            if end == n_toks:
                break
            pos += content_stride

        win_logits: list[np.ndarray] = []
        for i in range(0, len(windows), 8):
            win_logits.extend(self._run_batch(windows[i : i + 8]))

        merged = np.zeros((n_toks, win_logits[0].shape[-1]), dtype=np.float32)
        best_dist = np.full(n_toks, -1, dtype=np.int32)
        for ws, wl in zip(starts, win_logits):
            body = wl[1:-1]
            wlen = body.shape[0]
            for li in range(wlen):
                gi = ws + li
                dist = min(li, wlen - 1 - li)
                if ws == 0 and li < content_max // 2:
                    dist = max(dist, content_max // 2)
                if ws + wlen == n_toks and li > wlen // 2:
                    dist = max(dist, content_max // 2)
                if dist > best_dist[gi]:
                    best_dist[gi] = dist
                    merged[gi] = body[li]

        probs = _softmax(merged)
        pred_ids = np.argmax(probs, axis=-1)
        pred_scores = probs[np.arange(n_toks), pred_ids]

        raw_spans: list[tuple[str, int, int, list[float]]] = []
        cur_type: Optional[str] = None
        cur_s = cur_e = 0
        cur_sc: list[float] = []

        def flush() -> None:
            nonlocal cur_type, cur_sc
            if cur_type is not None and cur_e > cur_s:
                raw_spans.append((cur_type, cur_s, cur_e, list(cur_sc)))
            cur_type = None
            cur_sc = []

        for i in range(n_toks):
            lbl = self.id2label.get(int(pred_ids[i]), "O")
            cs, ce = full_offsets[i]
            if ce <= cs:
                continue
            sc = float(pred_scores[i])
            if lbl == "O":
                flush()
                continue
            pfx, et = lbl.split("-", 1)
            if pfx == "B":
                flush()
                cur_type, cur_s, cur_e, cur_sc = et, cs, ce, [sc]
            elif pfx == "I" and cur_type == et and cs <= cur_e + 2:
                cur_e = ce
                cur_sc.append(sc)
            else:
                flush()
                cur_type, cur_s, cur_e, cur_sc = et, cs, ce, [sc]
        flush()

        entities: list[PIIEntity] = []
        for et, s, e, scs in raw_spans:
            mean_sc = float(sum(scs) / max(1, len(scs)))
            if mean_sc < self.min_score:
                continue
            while s < e and text[s] in _PUNCT_STRIP:
                s += 1
            while e > s and text[e - 1] in _PUNCT_STRIP:
                e -= 1
            if e <= s:
                continue
            span = text[s:e]
            if et in ("PERSON", "ORG", "TITLE") and len(span) >= 3:
                ml = _LONG_JOSA_RE.search(span)
                if ml and ml.start() >= 2:
                    e = s + ml.start()
                    span = text[s:e]
                elif et == "PERSON" and len(span) >= 4 and not span.startswith(_COMPOUND_SURNAMES):
                    ms = _SHORT_JOSA_RE.search(span)
                    if ms and ms.start() >= 2:
                        e = s + ms.start()
                        span = text[s:e]
            if len(span) < 2:
                continue
            entities.append(PIIEntity(et, span, s, e, round(mean_sc, 4)))
        return entities


def main() -> int:
    parser = argparse.ArgumentParser(description="Run standalone Korean PII NER (ONNX CPU)")
    parser.add_argument("--model-dir", default=".", help="Directory containing onnx/model_int8.onnx & tokenizer.json")
    parser.add_argument("--text", required=True, help="Korean input text")
    args = parser.parse_args()
    det = KoreanPIINEROnnx(args.model_dir)
    print(json.dumps([asdict(e) for e in det.predict(args.text)], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

VISION_STANDALONE_INFERENCE_PY = '''"""Standalone Pure-CPU ONNX Inference for LocalPII D-FINE-N Visual PII Detector.

Classes: STAMP, SIGNATURE, ID_CARD, LICENSE_PLATE

Dependencies (zero PyTorch required):
    pip install onnxruntime opencv-python-headless numpy

CLI Example:
    python inference_onnx.py --image sample.jpg --redact-out sample_masked.png
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_THRESHOLDS = {
    "STAMP": 0.48,
    "SIGNATURE": 0.48,
    "ID_CARD": 0.50,
    "LICENSE_PLATE": 0.45,
}


@dataclass
class VisualDetection:
    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


def _iou(a: VisualDetection, b: VisualDetection) -> float:
    inter = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    ab = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    return inter / max(1e-6, aa + ab - inter)


class VisualPIIDFineOnnx:
    """Pure-CPU ONNX Runtime D-FINE-N 4-class visual PII detector."""

    def __init__(
        self,
        model_dir: str | Path = ".",
        *,
        onnx_file: str = "onnx/model.onnx",
        thresholds: Optional[dict[str, float]] = None,
        num_threads: int = 4,
        nms_iou: float = 0.55,
    ) -> None:
        base = Path(model_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(
            str(base / onnx_file), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        raw_map = json.loads((base / "label_map.json").read_text(encoding="utf-8"))
        self.id2label = {int(k): str(v) for k, v in raw_map.items()}
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        if thresholds:
            self.thresholds.update(thresholds)
        self.nms_iou = nms_iou

    def detect(self, img_bgr: np.ndarray) -> list[VisualDetection]:
        h, w = img_bgr.shape[:2]
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_LINEAR)
        inp = np.ascontiguousarray((resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...])

        logits, pred_boxes = self.session.run(None, {self.input_name: inp})
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits[0], -40.0, 40.0)))
        boxes = pred_boxes[0]
        num_queries, num_classes = scores.shape

        flat = scores.reshape(-1)
        min_thr = min(self.thresholds.values())
        cand_idx = np.where(flat >= min_thr)[0]
        if len(cand_idx) > num_queries:
            cand_idx = cand_idx[np.argsort(flat[cand_idx])[::-1][:num_queries]]

        dets: list[VisualDetection] = []
        for idx in cand_idx:
            sc = float(flat[idx])
            cid = int(idx % num_classes)
            qid = int(idx // num_classes)
            lbl = self.id2label[cid]
            if sc < self.thresholds.get(lbl, 0.50):
                continue
            cx, cy, bw, bh = boxes[qid]
            x1 = float(np.clip((cx - 0.5 * bw) * w, 0.0, w))
            y1 = float(np.clip((cy - 0.5 * bh) * h, 0.0, h))
            x2 = float(np.clip((cx + 0.5 * bw) * w, 0.0, w))
            y2 = float(np.clip((cy + 0.5 * bh) * h, 0.0, h))
            if (x2 - x1) < 8.0 or (y2 - y1) < 8.0:
                continue
            dets.append(VisualDetection(lbl, round(sc, 4), round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)))

        dets.sort(key=lambda d: d.score, reverse=True)
        kept: list[VisualDetection] = []
        for d in dets:
            if any(k.label == d.label and _iou(d, k) >= self.nms_iou for k in kept):
                continue
            kept.append(d)
        return kept

    def redact(self, img_bgr: np.ndarray, padding_px: int = 6) -> tuple[np.ndarray, list[VisualDetection]]:
        dets = self.detect(img_bgr)
        out = img_bgr.copy()
        h, w = out.shape[:2]
        for d in dets:
            x1 = max(0, int(d.x1) - padding_px)
            y1 = max(0, int(d.y1) - padding_px)
            x2 = min(w, int(d.x2) + padding_px)
            y2 = min(h, int(d.y2) + padding_px)
            out[y1:y2, x1:x2] = 0
        return out, dets


def main() -> int:
    parser = argparse.ArgumentParser(description="Run standalone D-FINE-N Visual PII detector (ONNX CPU)")
    parser.add_argument("--model-dir", default=".", help="Directory containing onnx/model.onnx & label_map.json")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--redact-out", default=None, help="Optional path to save black-masked PNG")
    args = parser.parse_args()

    bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")
    det = VisualPIIDFineOnnx(args.model_dir)
    if args.redact_out:
        masked, hits = det.redact(bgr)
        cv2.imwrite(args.redact_out, masked)
    else:
        hits = det.detect(bgr)
    print(json.dumps([asdict(h) for h in hits], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_vocab_from_tokenizer_json(tok_json_path: Path, vocab_out_path: Path) -> None:
    data = json.loads(tok_json_path.read_text(encoding="utf-8"))
    vocab = data.get("model", {}).get("vocab", {})
    if not vocab:
        return
    ordered = [tok for tok, _idx in sorted(vocab.items(), key=lambda kv: kv[1])]
    vocab_out_path.write_text("\n".join(ordered) + "\n", encoding="utf-8")


def _ner_readme(repo_id: str) -> str:
    return f"""---
language:
- ko
license: apache-2.0
library_name: transformers
pipeline_tag: token-classification
base_model:
- monologg/koelectra-small-v3-discriminator
- monologg/koelectra-base-v3-discriminator
tags:
- pii
- korean
- ner
- privacy
- redaction
- koelectra
- knowledge-distillation
- onnx
- cpu
- quantized
model-index:
- name: KoMask Korean PII KoELECTRA-small NER (39-BIO)
  results:
  - task:
      type: token-classification
      name: Korean PII NER (Clean-Room Group-Split Test)
    dataset:
      name: KoMask Clean-Room 39-BIO Synthetic + RapidOCR Test Set (4,095 samples)
      type: synthetic
    metrics:
    - type: f1
      value: 96.02
      name: Entity Micro F1 (%)
    - type: recall
      value: 97.88
      name: Entity Micro Recall (%)
    - type: precision
      value: 94.23
      name: Entity Micro Precision (%)
---

# KoMask — Korean PII KoELECTRA-small NER (`korean-pii-koelectra-small-ner-komask`)

> [한국어 안내](#-한국어-안내) | [English Documentation](#-english-documentation) · Author / Source: **[ChungRyeung/korean-pii-redactor-komask](https://github.com/ChungRyeung/korean-pii-redactor-komask)**

---

## 🇰🇷 한국어 안내

**오프라인·순수 CPU 환경에 최적화된 한국어 개인정보(PII) 19종 개체명 인식(39-BIO) 모델**입니다.  
한국어 사전학습 모델 `monologg/koelectra-small-v3-discriminator`(14M)를 기반으로, 동일 토크나이저를 공유하는 `monologg/koelectra-base-v3-discriminator`(110M) 교사 모델의 KL-Divergence 지식증류를 거쳐 제작했습니다.

- **이중 배포 포맷 지원**: PyTorch `transformers.pipeline`용 표준 `safetensors`와, PyTorch 없이 CPU만으로 문장당 **2.39 ms**에 추론하는 **14.58 MB QInt8 ONNX**(`onnx/model_int8.onnx`)를 함께 제공합니다.
- **100% 상용 안전·무실데이터**: 실제 개인정보 없이 클린룸 합성 한국어 문서·실제 `RapidOCR(PP-OCRv5_mobile)` 오인식 노이즈·하드 네거티브(28%)만으로 학습했으며, **Apache-2.0** 라이선스로 상용·비공개 배포가 가능합니다.

### 지원 한국어 개인정보 19종 (39 BIO 라벨)
- **고위험 식별자 (Tier-1, 5종)**: `RRN`(주민등록번호), `FGN`(외국인등록번호), `PASSPORT`(여권번호), `DRIVER_LICENSE`(운전면허번호), `CREDIT_CARD`(신용카드번호)
- **문맥·비정형 개인정보 (Tier-2, 14종)**: `PERSON`(성명), `PHONE`(전화번호), `EMAIL`(이메일), `ADDRESS`(상세·부분 주소), `BANK_ACCOUNT`(계좌번호), `BIZ_NUM`(사업자등록번호), `CORP_NUM`(법인등록번호), `VEHICLE_NO`(차량번호), `DOB`(생년월일), `ORG`(소속·기관), `TITLE`(직급·직함), `EMP_STU_ID`(사번·학번·환자번호), `USER_ID`(계정 ID), `IP_MAC`(IPv4/IPv6/MAC)

### 빠른 시작 (한국어)

**방법 1 — `transformers` 파이프라인 (PyTorch)**
```python
from transformers import pipeline

ner = pipeline(
    "token-classification",
    model="{repo_id}",
    aggregation_strategy="simple",
)
text = "어제 회의에서 박지훈이 서초동 래미안 102동 504호로 서류를 보냈고 한빛솔루션 김지은 과장이 확인했다."
for ent in ner(text):
    print(ent["entity_group"], ent["word"], round(ent["score"], 4))
```

**방법 2 — 순수 CPU ONNX (PyTorch 불필요 · 14.6 MB · ~2.4 ms)**
```bash
pip install huggingface_hub onnxruntime tokenizers numpy
```
```python
import sys
from huggingface_hub import snapshot_download

local_dir = snapshot_download(
    repo_id="{repo_id}",
    allow_patterns=["onnx/model_int8.onnx", "tokenizer.json", "label_map.json", "inference_onnx.py"],
)
sys.path.insert(0, local_dir)
from inference_onnx import KoreanPIINEROnnx

det = KoreanPIINEROnnx(local_dir, onnx_file="onnx/model_int8.onnx", num_threads=4)
print(det.predict("어제 회의에서 박지훈이 서초동 래미안 102동 504호로 서류를 보냈다."))
```

### 성능 요약
- **미관측 Group-Split 테스트 (4,095건)**: QInt8 ONNX 기준 **Recall 98.01% / Precision 95.52% / F1 96.75%** (핵심 비정형 `PERSON 99.8%`, `ADDRESS 99.7%`, `ORG 100%`, `TITLE 100%`).
- **OOD 하이브리드 평가 (7,900건)**: 정규식 단독 대비 비정형 자유 텍스트 재현율 **`0.00% → 97.79%`**, 전체 Tier-2 재현율 **`99.53%`**.

### ⚠️ 한계점 및 유의사항 (Limitations)
1. **합성 데이터 기반 도메인 갭**: 실제 개인정보를 사용하지 않은 클린룸 합성 데이터와 `RapidOCR` 노이즈로 학습되었습니다. 비표준 은어·신조어, 심하게 훼손된 스캔 OCR 문장, 희귀 외국인 음차 인명 등 실제 도메인에서는 지표가 달라질 수 있으므로 실문서 샘플 검증이 필요합니다.
2. **한국어 전용 모델**: `KoELECTRA-v3`(한국어 35,000 WordPiece) 기반이므로 영어·다국어 전용 문서에는 적합하지 않습니다.
3. **체크섬·화이트리스트 미포함**: 순수 신경망 NER 모델은 Luhn/주민번호/사업자번호 체크섬 검증이나 공용 메일(`noreply@`)·대표번호(`1588-`) 제외 규칙을 수행하지 않습니다. 실무 비식별화 파이프라인에서는 규칙 엔진(정규식+체크섬)과 병행하고 불확실 구간은 수동 검수(`REVIEW`)로 처리해야 합니다.
4. **법적 보증 부재**: 자동 탐지 모델은 개인정보 유출 위험을 줄이는 보조 도구이며, 단독 실행만으로 개인정보보호법(PIPA)·GDPR 등 법적 준수를 100% 보증하지 않습니다.

### 📄 라이선스 및 출처 표기 의무 (License & Mandatory Attribution)
- **배포 라이선스**: **Apache License 2.0** ([LICENSE](./LICENSE), [NOTICE](./NOTICE) 포함).
- **출처 표기 의무 (Apache-2.0 제4조 c·d항)**: 본 모델 가중치·코드 또는 이를 활용한 파생 저작물을 사용·재배포할 때는 반드시 **`LICENSE`와 `NOTICE` 파일을 함께 유지**하고, 원저작자 **`ChungRyeung (KoMask)`** 및 저장소 출처([`chungryeung/korean-pii-koelectra-small-ner-komask`](https://huggingface.co/chungryeung/korean-pii-koelectra-small-ner-komask), [GitHub](https://github.com/ChungRyeung/korean-pii-redactor-komask))를 명시해야 합니다.
- **상위 모델 및 참고 문헌**:
  - **KoELECTRA-v3 (`small` / `base`, Apache-2.0)**: Jangwon Park, [monologg/KoELECTRA](https://github.com/monologg/KoELECTRA) · [`monologg/koelectra-small-v3-discriminator`](https://huggingface.co/monologg/koelectra-small-v3-discriminator) · [`monologg/koelectra-base-v3-discriminator`](https://huggingface.co/monologg/koelectra-base-v3-discriminator)
  - **ELECTRA**: Clark et al. (ICLR 2020), *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators* ([arXiv:2003.10555](https://arxiv.org/abs/2003.10555))
  - **Knowledge Distillation**: Hinton et al. (2015), *Distilling the Knowledge in a Neural Network* ([arXiv:1503.02531](https://arxiv.org/abs/1503.02531))
  - **OCR 노이즈 생성**: RapidOCR / PP-OCRv5_mobile ([RapidAI/RapidOCR](https://github.com/RapidAI/RapidOCR), Apache-2.0)

---

## 🌐 English Documentation

**Offline, CPU-friendly Korean Personally Identifiable Information (PII) Named Entity Recognition model** trained from `monologg/koelectra-small-v3-discriminator` (14M params) via identical-tokenizer KL-Divergence Knowledge Distillation from a fine-tuned `monologg/koelectra-base-v3-discriminator` (110M) teacher.

Includes **both** standard Hugging Face `safetensors` weights (ready for `transformers.pipeline`) **and** pure-CPU `ONNX` weights (`onnx/model_int8.onnx`, **14.58 MB**, **2.39 ms/sentence** on 4 CPU threads, zero PyTorch required).

---

## Supported 19 PII Entity Types (39 BIO Labels)

| Tier | Entity Types |
| :--- | :--- |
| **Tier-1 (High-Risk Identifiers, 5)** | `RRN` (주민등록번호), `FGN` (외국인등록번호), `PASSPORT` (여권번호), `DRIVER_LICENSE` (운전면허번호), `CREDIT_CARD` (신용카드번호) |
| **Tier-2 (Contextual / Free-Text PII, 14)** | `PERSON` (성명), `PHONE` (전화번호), `EMAIL` (이메일), `ADDRESS` (상세·부분 주소), `BANK_ACCOUNT` (계좌번호), `BIZ_NUM` (사업자등록번호), `CORP_NUM` (법인등록번호), `VEHICLE_NO` (차량번호), `DOB` (생년월일), `ORG` (소속·기관), `TITLE` (직급·직함), `EMP_STU_ID` (사번·학번·환자번호), `USER_ID` (계정 ID), `IP_MAC` (IPv4/IPv6/MAC) |

---

## Quickstart 1 — Hugging Face `transformers` (PyTorch)

```python
from transformers import pipeline

ner = pipeline(
    "token-classification",
    model="{repo_id}",
    aggregation_strategy="simple",
)

text = "어제 회의에서 박지훈이 서초동 래미안 102동 504호로 서류를 보냈고 한빛솔루션 김지은 과장이 확인했다."
for ent in ner(text):
    print(ent["entity_group"], ent["word"], round(ent["score"], 4), (ent["start"], ent["end"]))
```

## Quickstart 2 — Pure CPU ONNX Runtime (Zero PyTorch, 14.6 MB, ~2.4 ms)

```bash
pip install huggingface_hub onnxruntime tokenizers numpy
```

```python
from huggingface_hub import snapshot_download
from pathlib import Path
import sys

local_dir = snapshot_download(
    repo_id="{repo_id}",
    allow_patterns=["onnx/model_int8.onnx", "tokenizer.json", "label_map.json", "inference_onnx.py"],
)
sys.path.insert(0, local_dir)
from inference_onnx import KoreanPIINEROnnx

det = KoreanPIINEROnnx(local_dir, onnx_file="onnx/model_int8.onnx", num_threads=4)
hits = det.predict("어제 회의에서 박지훈이 서초동 래미안 102동 504호로 서류를 보냈다.")
print(hits)
```

---

## Evaluation Results

### 1. Held-Out Group-Split Test Set (4,095 samples, 0% template family leakage, incl. RapidOCR noise)

| Variant | Size | Recall | Precision | Micro F1 | Tier-2 Floor | Avg CPU Latency (4T) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct Fine-Tuned `small` (FP32) | 56.5 MB | 94.31% | 82.53% | 88.03% | 89.57% | — |
| Teacher `base-v3` (110M, FP32) | ~440 MB | 97.93% | 92.77% | 95.28% | 99.14% | — |
| **Distilled `small` ONNX FP32** | 56.47 MB | 98.04% | 95.88% | 96.95% | 99.49% | 4.72 ms |
| **Distilled `small` ONNX QInt8 (`onnx/model_int8.onnx`)** | **14.58 MB** | **98.01%** | **95.52%** | **96.75%** | **99.49%** | **2.39 ms** |

Core free-text entity performance (PyTorch Distilled Checkpoint on unseen template families):
- `PERSON`: **99.81% Recall / 99.66% Precision** (2,641 spans)
- `ADDRESS`: **99.69% Recall / 99.69% Precision** (962 spans)
- `ORG`: **100.00% Recall / 100.00% Precision** (673 spans)
- `TITLE`: **100.00% Recall / 99.80% Precision** (508 spans)

### 2. Out-of-Distribution (OOD) Hybrid Pipeline Evaluation (7,900 cases, disjoint entity/company/street pools)
When combined with deterministic checksum regex + context verification:
- **Unlabeled Free-Text Tier-2 Recall**: `0.00%` (regex-only baseline) → **`97.79%`**
- **Overall Tier-2 Recall / Precision**: **`99.53% / 95.41%`**

---

## Training & Data Provenance (100% Clean-Room & Privacy-Safe)

- **Zero Real Personal Data**: Trained exclusively on programmatically synthesized Korean business/civil/medical/HR/IT documents with fictional names, addresses, and checksum-valid synthetic identifiers, augmented with real `RapidOCR (PP-OCRv5_mobile)` rendering & alignment noise and 28% hard negatives.
- **License**: **Apache-2.0** (safe for commercial and closed-source redistribution). Derived from `monologg/koelectra-small-v3-discriminator` (Apache-2.0) and distilled from `monologg/koelectra-base-v3-discriminator` (Apache-2.0).

## Limitations & Out-of-Scope Use

1. **Synthetic Data Domain Gap**: Trained exclusively on clean-room synthetic Korean documents augmented with real `RapidOCR (PP-OCRv5_mobile)` noise (zero real personal data). Accuracy may drop on domain-specific jargon, heavily degraded scans, informal chat slang, or rare transliterated foreign names. Always benchmark on a representative sample of your real documents before production use.
2. **Korean-Only Scope**: Uses the Korean 35,000-token `KoELECTRA-v3` WordPiece vocabulary and Korean particle/boundary conventions; not suitable for English-only or multilingual non-Korean text.
3. **Hybrid Architecture Recommended**: Neural NER does not perform deterministic checksum validation (Luhn, RRN/Biz/Corp checksums) or public allowlist filtering (`noreply@`, `support@`, `1588-xxxx`). In production redaction pipelines, combine this model with deterministic regex/checksum rules and route low-confidence Tier-2 spans to human review.
4. **No Legal Compliance Guarantee**: Automated PII detection assists privacy workflows but does not by itself guarantee 100% regulatory compliance (e.g., Korea PIPA, GDPR) without human verification and fail-closed redaction checks.

## License & Mandatory Attribution

- **License**: **Apache License 2.0** (full text in [`LICENSE`](./LICENSE); mandatory attribution notice in [`NOTICE`](./NOTICE)).
- **Attribution Requirement (Apache-2.0 Section 4(c)–(d))**: Commercial use, modification, and redistribution are permitted **provided that** you retain [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE), state any changes made, and visibly credit **`ChungRyeung (KoMask)`** with a reference to [`{repo_id}`](https://huggingface.co/{repo_id}) and [https://github.com/ChungRyeung/korean-pii-redactor-komask](https://github.com/ChungRyeung/korean-pii-redactor-komask).
- **Upstream Components**:
  - `monologg/koelectra-small-v3-discriminator` — Apache-2.0
  - `monologg/koelectra-base-v3-discriminator` (distillation teacher) — Apache-2.0
  - `RapidOCR (PP-OCRv5_mobile)` (offline training OCR noise loop only) — Apache-2.0
  - Training corpus: 100% clean-room programmatic synthesis (no copyleft/NC/CC-BY-SA datasets, zero real personal data).

## References & Citations

- **KoELECTRA**: Park, Jangwon (2020). *KoELECTRA: Pretrained ELECTRA Model for Korean*. [https://github.com/monologg/KoELECTRA](https://github.com/monologg/KoELECTRA) · [`monologg/koelectra-small-v3-discriminator`](https://huggingface.co/monologg/koelectra-small-v3-discriminator) · [`monologg/koelectra-base-v3-discriminator`](https://huggingface.co/monologg/koelectra-base-v3-discriminator)
- **ELECTRA**: Clark, K., Luong, M.-T., Le, Q. V., & Manning, C. D. (2020). *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators*. ICLR 2020. [arXiv:2003.10555](https://arxiv.org/abs/2003.10555)
- **Knowledge Distillation**: Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
- **RapidOCR / PP-OCRv5**: [https://github.com/RapidAI/RapidOCR](https://github.com/RapidAI/RapidOCR) (Apache-2.0)
- **Tooling**: Hugging Face `transformers` & `tokenizers` (Apache-2.0), Microsoft `ONNX Runtime` (MIT)

```bibtex
@misc{{chungryeung2026komask_ner,
  author       = {{ChungRyeung}},
  title        = {{KoMask: Offline CPU-Only Korean PII KoELECTRA-small NER (39-BIO)}},
  year         = {{2026}},
  publisher    = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/{repo_id}}}}}
}}

@misc{{park2020koelectra,
  author       = {{Jangwon Park}},
  title        = {{KoELECTRA: Pretrained ELECTRA Model for Korean}},
  year         = {{2020}},
  publisher    = {{GitHub}},
  howpublished = {{\\url{{https://github.com/monologg/KoELECTRA}}}}
}}

@inproceedings{{clark2020electra,
  title     = {{ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators}},
  author    = {{Kevin Clark and Minh-Thang Luong and Quoc V. Le and Christopher D. Manning}},
  booktitle = {{International Conference on Learning Representations (ICLR)}},
  year      = {{2020}}
}}
```
"""


def _vision_readme(repo_id: str) -> str:
    return f"""---
license: apache-2.0
library_name: transformers
pipeline_tag: object-detection
base_model:
- ustc-community/dfine-nano-coco
tags:
- pii
- privacy
- redaction
- object-detection
- d-fine
- document-ai
- korean
- stamp
- signature
- id-card
- license-plate
- onnx
- cpu
model-index:
- name: KoMask Korean Visual PII D-FINE-N Detector (4-Class)
  results:
  - task:
      type: object-detection
      name: Korean Visual PII Detection (4-Class Synthetic OOD Benchmark)
    dataset:
      name: KoMask Clean-Room Visual OOD Benchmark (400 images, 509 boxes, 80 hard negatives)
      type: synthetic
    metrics:
    - type: map
      value: 99.27
      name: mAP@50 (%)
    - type: recall
      value: 98.82
      name: Overall Recall@0.5 (%)
    - type: precision
      value: 99.21
      name: Overall Precision@0.5 (%)
---

# KoMask — Korean Visual PII D-FINE-N (`korean-pii-dfine-n-vision-komask`)

> [한국어 안내](#-한국어-안내) | [English Documentation](#-english-documentation) · Author / Source: **[ChungRyeung/korean-pii-redactor-komask](https://github.com/ChungRyeung/korean-pii-redactor-komask)**

---

## 🇰🇷 한국어 안내

**한국 문서·이미지 속 시각 개인정보(도장·서명·신분증·차량번호판) 4종을 탐지·마스킹하는 초경량(15 MB) 순수 CPU 객체 탐지 모델**입니다.  
`ustc-community/dfine-nano-coco`(Apache-2.0, HGNetv2-N, 3.8M params, NMS-free)를 기반으로 한국 문서·신분증·번호판 4클래스에 특화 파인튜닝했습니다.

- **이중 배포 포맷 지원**: PyTorch `transformers`(`DFineForObjectDetection` + `AutoImageProcessor`)용 `safetensors`와, PyTorch 없이 CPU 4스레드 기준 **56.2 ms/장**에 동작하는 비트 일치 **FP32 ONNX**(`onnx/model.onnx`, 15.35 MB, 좌표 오차 `4.9e-6`)를 함께 제공합니다.
- **지원 4종 클래스 (한국 특화)**:
  - `0: STAMP` — 한국 개인 원형/타원 막도장·인감 및 사각 법인직인
  - `1: SIGNATURE` — 계약서·동의서 위 한글/영문 필기 서명
  - `2: ID_CARD` — 대한민국 주민등록증, 자동차운전면허증, 신·구형 여권 신원면
  - `3: LICENSE_PLATE` — 한국 7종 차량번호판(신형 8자리 파란 띠, 7자리 흰색, 영업용 노랑, 전기차 하늘색, 법인 연두색, 구형 2줄 녹색 등)

### 빠른 시작 (한국어)

**방법 1 — `transformers` (PyTorch)**
```python
import torch
from PIL import Image
from transformers import AutoImageProcessor, DFineForObjectDetection

model_id = "{repo_id}"
processor = AutoImageProcessor.from_pretrained(model_id)
model = DFineForObjectDetection.from_pretrained(model_id).eval()

image = Image.open("document.jpg").convert("RGB")
inputs = processor(images=image, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)

res = processor.post_process_object_detection(
    outputs, target_sizes=torch.tensor([image.size[::-1]]), threshold=0.45
)[0]
for score, label_id, box in zip(res["scores"], res["labels"], res["boxes"]):
    print(model.config.id2label[label_id.item()], round(score.item(), 4), [round(x, 1) for x in box.tolist()])
```

**방법 2 — 순수 CPU ONNX + 즉시 흑색 마스킹 (PyTorch 불필요 · 15.4 MB · ~56 ms)**
```bash
pip install huggingface_hub onnxruntime opencv-python-headless numpy
```
```python
import cv2, sys
from huggingface_hub import snapshot_download

local_dir = snapshot_download(
    repo_id="{repo_id}",
    allow_patterns=["onnx/model.onnx", "label_map.json", "inference_onnx.py"],
)
sys.path.insert(0, local_dir)
from inference_onnx import VisualPIIDFineOnnx

det = VisualPIIDFineOnnx(local_dir, num_threads=4)
masked, detections = det.redact(cv2.imread("document.jpg"), padding_px=6)
cv2.imwrite("document_redacted.png", masked)
print(detections)
```

### 평가 요약
- **합성 독립 OOD 평가 (400장, 폰트·배경·조명 분리)**: **mAP@50 99.27%**, 전체 **Recall 98.82% / Precision 99.21%**, 하드 네거티브(적색 `[필독]` 박스·라인차트·명함·도로표지판 80장) **오탐 `0/80 (0.0%)`**.

### ⚠️ 한계점 및 유의사항 (Limitations — 필독)
1. **100% 합성 데이터 학습 및 실사 도메인 갭**: 실제 개인정보 보호와 상용 라이선스 청정성 확보를 위해 100% 가상 합성 이미지로만 학습되었습니다. 실제 스마트폰으로 촬영한 신분증(홀로그램 빛 반사·복잡한 책상 배경), 실제 도로·주차장·블랙박스 번호판, 실제 다양한 손글씨 서명·번진 인주 도장에서는 **도메인 갭으로 성능이 크게 하락할 수 있습니다**. 상용 운영 전 반드시 자체 실사 검증셋(클래스당 100~200장 권장)으로 검증하고 필요 시 실사 데이터로 추가 파인튜닝하십시오.
2. **한국 시각 서식 특화 범위**: 대한민국 주민등록증·운전면허증·여권, 한국식 원형/사각 도장, 한국 7종 차량번호판에 특화되어 있으며 해외 신분증·해외 번호판은 지원 범위 밖입니다.
3. **QR 코드와의 시각적 혼동**: 흑백 정사각형 QR 코드가 사각 법인직인(`STAMP`)으로 오인될 수 있습니다. 실무 파이프라인에서는 `zxing-cpp` 등 결정론적 QR 디코더를 병행해 QR 확정 영역과 겹치는 `STAMP` 탐지를 제외하는 구성을 권장합니다.
4. **얼굴 탐지 미포함 및 법적 보증 부재**: 본 모델은 인물 얼굴(`FACE`)을 탐지하지 않으므로 OpenCV YuNet(MIT) 등 별도 얼굴 탐지기와 병행해야 하며, 자동 마스킹만으로 법적 준수(PIPA/GDPR)를 100% 보증하지 않습니다.

### 📄 라이선스 및 출처 표기 의무 (License & Mandatory Attribution)
- **배포 라이선스**: **Apache License 2.0** ([LICENSE](./LICENSE), [NOTICE](./NOTICE) 포함).
- **출처 표기 의무 (Apache-2.0 제4조 c·d항)**: 본 모델 가중치·코드 또는 이를 활용한 파생 저작물을 사용·재배포할 때는 반드시 **`LICENSE`와 `NOTICE` 파일을 함께 유지**하고, 원저작자 **`ChungRyeung (KoMask)`** 및 저장소 출처([`chungryeung/korean-pii-dfine-n-vision-komask`](https://huggingface.co/chungryeung/korean-pii-dfine-n-vision-komask), [GitHub](https://github.com/ChungRyeung/korean-pii-redactor-komask))를 명시해야 합니다.
- **상위 모델 및 참고 문헌**:
  - **D-FINE (`ustc-community/dfine-nano-coco`, Apache-2.0)**: Peng et al. (ICLR 2025), *D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement* ([arXiv:2410.13842](https://arxiv.org/abs/2410.13842) · [Peterande/D-FINE](https://github.com/Peterande/D-FINE) · [`ustc-community/dfine-nano-coco`](https://huggingface.co/ustc-community/dfine-nano-coco))
  - **RT-DETR**: Zhao et al. (CVPR 2024), *DETRs Beat YOLOs on Real-time Object Detection* ([arXiv:2304.08069](https://arxiv.org/abs/2304.08069))
  - **COCO Dataset**: Lin et al. (ECCV 2014), *Microsoft COCO: Common Objects in Context* (기반 가중치 사전학습 데이터셋)

---

## 🌐 English Documentation

**Ultra-lightweight (~15 MB), NMS-free, CPU-friendly visual PII object detector** fine-tuned from `ustc-community/dfine-nano-coco` (Apache-2.0, HGNetv2-N, 3.8M params) to detect and redact sensitive visual regions in Korean documents and images.

Includes **both** standard Hugging Face `safetensors` weights (`DFineForObjectDetection` + `AutoImageProcessor`) **and** a bit-exact pure-CPU FP32 ONNX export (`onnx/model.onnx`, **15.35 MB**, **56.2 ms/image** on 4 CPU threads, max bbox diff `4.9e-6`).

---

## Supported Classes

| ID | Label | Description | Default Threshold |
| :---: | :--- | :--- | :---: |
| `0` | `STAMP` | Korean personal circular/oval seals (막도장/인감) & square corporate seals (법인직인) | `0.48` |
| `1` | `SIGNATURE` | Handwritten Korean & English cursive signatures on documents | `0.48` |
| `2` | `ID_CARD` | Korean Resident Registration Card (주민등록증), Driver's License (운전면허증), Passport bio page (여권) | `0.50` |
| `3` | `LICENSE_PLATE` | Korean vehicle license plates (white 7/8-digit, EV blue, taxi yellow, corporate lime, green 2-line) | `0.45` |

---

## Quickstart 1 — Hugging Face `transformers` (PyTorch)

```python
import torch
from PIL import Image
from transformers import AutoImageProcessor, DFineForObjectDetection

model_id = "{repo_id}"
processor = AutoImageProcessor.from_pretrained(model_id)
model = DFineForObjectDetection.from_pretrained(model_id).eval()

image = Image.open("document.jpg").convert("RGB")
inputs = processor(images=image, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)

results = processor.post_process_object_detection(
    outputs, target_sizes=torch.tensor([image.size[::-1]]), threshold=0.45
)[0]

for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
    print(model.config.id2label[label_id.item()], round(score.item(), 4), [round(x, 1) for x in box.tolist()])
```

## Quickstart 2 — Pure CPU ONNX Runtime + Instant Redaction (Zero PyTorch, 15.4 MB, ~56 ms)

```bash
pip install huggingface_hub onnxruntime opencv-python-headless numpy
```

```python
import cv2, sys
from huggingface_hub import snapshot_download

local_dir = snapshot_download(
    repo_id="{repo_id}",
    allow_patterns=["onnx/model.onnx", "label_map.json", "inference_onnx.py"],
)
sys.path.insert(0, local_dir)
from inference_onnx import VisualPIIDFineOnnx

det = VisualPIIDFineOnnx(local_dir, num_threads=4)
img = cv2.imread("document.jpg")
masked_img, detections = det.redact(img, padding_px=6)
cv2.imwrite("document_redacted.png", masked_img)
print(detections)
```

---

## Synthetic OOD Benchmark Results (400 Images, Disjoint Fonts / Palettes / Lighting)

| Class | GT Boxes | Recall (IoU≥0.5) | Precision (IoU≥0.5) | AP@50 |
| :--- | ---: | ---: | ---: | ---: |
| `STAMP` | 165 | **100.00%** | **99.40%** | 100.00% |
| `SIGNATURE` | 158 | **99.37%** | **98.74%** | 99.96% |
| `ID_CARD` | 88 | **100.00%** | **100.00%** | 99.97% |
| `LICENSE_PLATE` | 98 | **94.90%** *(93/93 visible = 100%)* | **98.94%** | 97.16% |
| **Hard Negatives** (80 clean docs & street signs) | 0 | — | **0 / 80 FP (0.00%)** | — |

- **CPU ONNX Inference Latency (4 threads, 640×640)**: Average **56.2 ms**, P95 **61.2 ms**
- **ONNX vs PyTorch Parity**: Max bbox coordinate diff **`4.9e-6`** (FP32 preserved intentionally for small stamps & distant plates)

---

## Limitations & Out-of-Scope Use (Important)

1. **Synthetic-Only Training & Real-World Domain Gap**: Trained exclusively on clean-room synthetic Korean documents, fictional mock ID cards, procedural seals/signatures, and synthetic vehicle plates (4,800 train / 600 val / 400 disjoint OOD eval images; **zero real personal data**). Real camera photos—such as cluttered desks, specular glare on plastic ID holograms, extreme viewing angles, dashcam motion blur, real outdoor lighting, and diverse authentic handwriting—will exhibit domain shift. **Validate on a real-world benchmark (recommended 100–200 real samples per class) and fine-tune further on real domain data before autonomous production deployment.**
2. **Korea-Specific Scope**: Trained specifically on Korean personal/corporate red seals, Korean ID documents (RRN card, Korean driver's license, ROK passport), and Korean 7-type license plates. Non-Korean IDs and foreign license plates are out of scope.
3. **QR Code Overlap**: Square monochrome QR codes can visually resemble square Korean corporate seals (`STAMP`). Pair this detector with a deterministic barcode/QR decoder (e.g., `zxing-cpp`, Apache-2.0) and suppress `STAMP` detections overlapping decoded QR polygons.
4. **No Face Detection & No Legal Guarantee**: Does not detect human faces (`FACE`); pair with a dedicated face detector (e.g., OpenCV YuNet, MIT) for portrait/photo anonymization. Automated detection does not replace human review for legal/regulatory compliance (PIPA / GDPR).

## License & Mandatory Attribution

- **License**: **Apache License 2.0** (full text in [`LICENSE`](./LICENSE); mandatory attribution notice in [`NOTICE`](./NOTICE)).
- **Attribution Requirement (Apache-2.0 Section 4(c)–(d))**: Commercial use, modification, and redistribution are permitted **provided that** you retain [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE), state any changes made, and visibly credit **`ChungRyeung (KoMask)`** with a reference to [`{repo_id}`](https://huggingface.co/{repo_id}) and [https://github.com/ChungRyeung/korean-pii-redactor-komask](https://github.com/ChungRyeung/korean-pii-redactor-komask).
- **Upstream Components**:
  - `ustc-community/dfine-nano-coco` (HGNetv2-N / D-FINE-N) — Apache-2.0
  - Training imagery: 100% clean-room programmatic synthesis (zero real personal data; open-source fonts such as Noto/Nanum were used solely to rasterize training pixels and are not redistributed).

## References & Citations

- **D-FINE**: Peng, Y., Li, H., Wu, P., Zhang, Y., Sun, X., & Wu, F. (2024). *D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement*. ICLR 2025. [arXiv:2410.13842](https://arxiv.org/abs/2410.13842) · [https://github.com/Peterande/D-FINE](https://github.com/Peterande/D-FINE) · [`ustc-community/dfine-nano-coco`](https://huggingface.co/ustc-community/dfine-nano-coco)
- **RT-DETR**: Zhao, Y., Lv, W., Xu, S., Wei, J., Wang, G., Dang, Q., Liu, Y., & Chen, J. (2024). *DETRs Beat YOLOs on Real-time Object Detection*. CVPR 2024. [arXiv:2304.08069](https://arxiv.org/abs/2304.08069)
- **COCO**: Lin, T.-Y., et al. (2014). *Microsoft COCO: Common Objects in Context*. ECCV 2014.
- **Tooling**: Hugging Face `transformers` (`DFineForObjectDetection`, Apache-2.0), Microsoft `ONNX Runtime` (MIT), OpenCV (Apache-2.0)

```bibtex
@misc{{chungryeung2026komask_vision,
  author       = {{ChungRyeung}},
  title        = {{KoMask: Offline CPU-Only Korean Visual PII D-FINE-N Detector (4-Class)}},
  year         = {{2026}},
  publisher    = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/{repo_id}}}}}
}}

@inproceedings{{peng2025dfine,
  title     = {{D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement}},
  author    = {{Yansong Peng and Hebei Li and Peixi Wu and Yueyi Zhang and Xiaoyan Sun and Feng Wu}},
  booktitle = {{International Conference on Learning Representations (ICLR)}},
  year      = {{2025}}
}}
```
"""


def build_ner_package(out_dir: Path, namespace: str) -> dict:
    ckpt = ROOT / "training" / "checkpoints" / "koelectra_small_kd_ner"
    onnx_int8 = ROOT / "models" / "ner" / "koelectra_small_int8.onnx"
    onnx_fp32 = ROOT / "training" / "onnx_compare" / "koelectra_fp32.onnx"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "onnx").mkdir(parents=True, exist_ok=True)

    # Copy safetensors, config, tokenizer.json, label_map
    for fname in ("model.safetensors", "config.json", "tokenizer.json", "label_map.json"):
        shutil.copy2(ckpt / fname, out_dir / fname)

    # Sanitize tokenizer_config.json (remove offline training flags!)
    tok_cfg = json.loads((ckpt / "tokenizer_config.json").read_text(encoding="utf-8"))
    tok_cfg.pop("is_local", None)
    tok_cfg.pop("local_files_only", None)
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Generate vocab.txt and special_tokens_map.json for broad transformers 4.x & 5.x compatibility
    _write_vocab_from_tokenizer_json(out_dir / "tokenizer.json", out_dir / "vocab.txt")
    special_map = {
        "cls_token": "[CLS]",
        "mask_token": "[MASK]",
        "pad_token": "[PAD]",
        "sep_token": "[SEP]",
        "unk_token": "[UNK]",
    }
    (out_dir / "special_tokens_map.json").write_text(
        json.dumps(special_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Copy ONNX exports
    shutil.copy2(onnx_int8, out_dir / "onnx" / "model_int8.onnx")
    if onnx_fp32.is_file():
        shutil.copy2(onnx_fp32, out_dir / "onnx" / "model_fp32.onnx")

    repo_id = f"{namespace}/korean-pii-koelectra-small-ner-komask"
    (out_dir / "inference_onnx.py").write_text(NER_STANDALONE_INFERENCE_PY, encoding="utf-8")
    (out_dir / "README.md").write_text(_ner_readme(repo_id), encoding="utf-8")
    (out_dir / "LICENSE").write_text(APACHE_2_0_LICENSE, encoding="utf-8")
    (out_dir / "NOTICE").write_text(
        "KoMask — Korean PII KoELECTRA-small NER (korean-pii-koelectra-small-ner-komask)\n"
        "Copyright (c) 2026 ChungRyeung (https://github.com/ChungRyeung/korean-pii-redactor-komask)\n"
        "Licensed under the Apache License, Version 2.0.\n\n"
        "REQUIRED ATTRIBUTION NOTICE (Apache License 2.0, Section 4(c)-(d)):\n"
        "This work or derivative work includes model weights and/or code derived from\n"
        "KoMask (korean-pii-koelectra-small-ner-komask) developed by ChungRyeung.\n"
        f"- Hugging Face: https://huggingface.co/{repo_id}\n"
        "- GitHub: https://github.com/ChungRyeung/korean-pii-redactor-komask\n"
        "Any redistribution or derivative work MUST retain this NOTICE file and\n"
        "clearly attribute ChungRyeung (KoMask) as well as the upstream authors below.\n\n"
        "Modifications from Upstream:\n"
        "- Fine-tuned for 39-BIO Korean PII token classification using clean-room synthetic data.\n"
        "- Distilled via token-level KL-divergence from a fine-tuned KoELECTRA-base-v3 teacher.\n"
        "- Exported to eager-attention FP32 ONNX and QInt8 Dynamic ONNX for CPU inference.\n\n"
        "Upstream Pretrained Checkpoints & References:\n"
        "- monologg/koelectra-small-v3-discriminator (Apache-2.0, Jangwon Park)\n"
        "  https://huggingface.co/monologg/koelectra-small-v3-discriminator\n"
        "  https://github.com/monologg/KoELECTRA\n"
        "- monologg/koelectra-base-v3-discriminator (Apache-2.0, distillation teacher)\n"
        "  https://huggingface.co/monologg/koelectra-base-v3-discriminator\n"
        "- RapidOCR / PP-OCRv5_mobile (Apache-2.0, used for offline OCR noise simulation)\n"
        "  https://github.com/RapidAI/RapidOCR\n",
        encoding="utf-8",
    )

    files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    return {
        "repo_id": repo_id,
        "path": str(out_dir),
        "total_mb": round(sum(p.stat().st_size for p in files) / 1e6, 2),
        "files": {str(p.relative_to(out_dir)).replace("\\", "/"): {"mb": round(p.stat().st_size / 1e6, 2), "sha256": _sha256(p)[:16]} for p in files},
    }


def build_vision_package(out_dir: Path, namespace: str) -> dict:
    ckpt = ROOT / "training" / "checkpoints" / "dfine_n_pii"
    base_dir = ROOT / "training" / "base_models" / "dfine-nano-coco"
    onnx_fp32 = ROOT / "models" / "vision" / "dfine_n_pii.onnx"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "onnx").mkdir(parents=True, exist_ok=True)

    for fname in ("model.safetensors", "config.json", "label_map.json"):
        shutil.copy2(ckpt / fname, out_dir / fname)
    shutil.copy2(base_dir / "preprocessor_config.json", out_dir / "preprocessor_config.json")
    shutil.copy2(onnx_fp32, out_dir / "onnx" / "model.onnx")

    repo_id = f"{namespace}/korean-pii-dfine-n-vision-komask"
    (out_dir / "inference_onnx.py").write_text(VISION_STANDALONE_INFERENCE_PY, encoding="utf-8")
    (out_dir / "README.md").write_text(_vision_readme(repo_id), encoding="utf-8")
    (out_dir / "LICENSE").write_text(APACHE_2_0_LICENSE, encoding="utf-8")
    (out_dir / "NOTICE").write_text(
        "KoMask — Korean Visual PII D-FINE-N Detector (korean-pii-dfine-n-vision-komask)\n"
        "Copyright (c) 2026 ChungRyeung (https://github.com/ChungRyeung/korean-pii-redactor-komask)\n"
        "Licensed under the Apache License, Version 2.0.\n\n"
        "REQUIRED ATTRIBUTION NOTICE (Apache License 2.0, Section 4(c)-(d)):\n"
        "This work or derivative work includes model weights and/or code derived from\n"
        "KoMask (korean-pii-dfine-n-vision-komask) developed by ChungRyeung.\n"
        f"- Hugging Face: https://huggingface.co/{repo_id}\n"
        "- GitHub: https://github.com/ChungRyeung/korean-pii-redactor-komask\n"
        "Any redistribution or derivative work MUST retain this NOTICE file and\n"
        "clearly attribute ChungRyeung (KoMask) as well as the upstream authors below.\n\n"
        "Modifications from Upstream:\n"
        "- Replaced 80-class COCO head with 4-class Korean visual PII head (STAMP, SIGNATURE, ID_CARD, LICENSE_PLATE).\n"
        "- Fine-tuned on 100% clean-room synthetic Korean document & scene imagery.\n"
        "- Exported to eager-attention FP32 ONNX for pure-CPU ONNX Runtime inference.\n\n"
        "Upstream Pretrained Checkpoint & References:\n"
        "- ustc-community/dfine-nano-coco (Apache-2.0, Peng et al., USTC)\n"
        "  https://huggingface.co/ustc-community/dfine-nano-coco\n"
        "  https://github.com/Peterande/D-FINE\n"
        "  Paper: D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement (arXiv:2410.13842)\n",
        encoding="utf-8",
    )

    files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    return {
        "repo_id": repo_id,
        "path": str(out_dir),
        "total_mb": round(sum(p.stat().st_size for p in files) / 1e6, 2),
        "files": {str(p.relative_to(out_dir)).replace("\\", "/"): {"mb": round(p.stat().st_size / 1e6, 2), "sha256": _sha256(p)[:16]} for p in files},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Hugging Face Hub release directories for LocalPII models")
    parser.add_argument("--namespace", default="chungryeung", help="Hugging Face username or organization")
    parser.add_argument("--out-root", type=Path, default=ROOT / "release" / "huggingface")
    args = parser.parse_args()

    ner_info = build_ner_package(args.out_root / "korean-pii-koelectra-small-ner-komask", args.namespace)
    vis_info = build_vision_package(args.out_root / "korean-pii-dfine-n-vision-komask", args.namespace)
    summary = {"ner": ner_info, "vision": vis_info}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
