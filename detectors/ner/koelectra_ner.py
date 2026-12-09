"""Pure CPU ONNX Runtime + Rust Tokenizers KoELECTRA NER Detector (PKG-001 Compliant).

Zero PyTorch / Transformers dependency at runtime.
Implements:
- Sliding window (max_length=256, stride=224, overlap=32)
- Boundary-distance-weighted logit selection across overlapping windows
- Safe BIO decoding + conservative trailing Korean particle trim for PERSON/ORG/TITLE
- Explicit CPUExecutionProvider check (SEC-002)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from core.security.cpu_guard import create_cpu_session_options, verify_ort_cpu_only
from detectors.ner.labels import ID2LABEL, TIER1_SET

# Trailing Korean particles (formal & colloquial) occasionally attached to NER spans
_LONG_JOSA_RE = re.compile(
    r"(?:한테서|한테는|한테도|한테|에게서|에게는|에게도|에게|께서|에서|으로|로부터|부터|까지|처럼|보다|이랑은|이랑도|이랑|랑은|랑도|하고|보고|더러|조차|마저|밖에|같이|만큼|입니다|이에요|예요|이야|이라서|이라고|이라는|이라며|이나|이든|이든지|이죠|이네|이구나|이군요|이네요|이잖아|이거든요)$"
)
_SHORT_JOSA_RE = re.compile(r"(?:은|는|이|가|을|를|의|와|과|도|만|로|랑|께|야|아|나|든|죠|네)$")
_COMPOUND_SURNAMES = ("남궁", "선우", "제갈", "황보", "사공", "독고", "서문")
_PUNCT_STRIP = " ,.;:{}<>\"'·•"

_PUBLIC_EMAIL_PREFIXES = ("noreply@", "no-reply@", "support@", "info@", "admin@", "help@", "webmaster@", "contact@", "privacy@")
_GENERIC_USERID_STOPWORDS = {"login", "user", "userid", "admin", "id", "email", "mail", "password", "pass", "pw", "name", "account", "log"}
_VEH_HANGUL_RE = re.compile(r"[가-힣]")
_EMAIL_SANITY_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_PHONE_REP_RE = re.compile(r"^(?:15\d{2}|16\d{2}|18\d{2}|080)[ -]?\d{3,4}")


def _passes_structural_sanity(etype: str, span_txt: str, full_text: str, s: int, e: int) -> bool:
    """Universal structural sanity filters preventing neural token drift on formatted types."""
    if etype == "EMAIL":
        if not _EMAIL_SANITY_RE.match(span_txt):
            return False
        if span_txt.lower().startswith(_PUBLIC_EMAIL_PREFIXES):
            return False
    elif etype == "PHONE":
        if _PHONE_REP_RE.match(span_txt):
            return False
        if not (span_txt.startswith("0") or span_txt.startswith("+82") or span_txt.startswith("82-")):
            return False
        digits = re.sub(r"\D", "", span_txt)
        if not (8 <= len(digits) <= 13):
            return False
    elif etype == "VEHICLE_NO":
        digits = re.sub(r"\D", "", span_txt)
        if not _VEH_HANGUL_RE.search(span_txt) or len(digits) < 5:
            return False
    elif etype == "IP_MAC":
        if "." not in span_txt and ":" not in span_txt:
            return False
    elif etype == "USER_ID":
        # Reject mid-word ASCII fragments (e.g., 'Log' inside 'Login') & generic field words
        if s > 0 and full_text[s - 1].isascii() and full_text[s - 1].isalnum():
            return False
        if e < len(full_text) and full_text[e].isascii() and full_text[e].isalnum():
            return False
        if span_txt.lower().lstrip("@") in _GENERIC_USERID_STOPWORDS:
            return False
        if len(span_txt) < 3:
            return False
    elif etype == "PERSON":
        # Reject mid-word Hangul suffix splits only (never drop names followed by particles/honorifics)
        if s > 0 and "가" <= full_text[s - 1] <= "힣":
            return False
    return True


@dataclass(slots=True)
class NERMatch:
    entity_type: str
    risk_tier: str
    start: int
    end: int
    confidence: float


def _softmax_2d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(np.sum(exp, axis=-1, keepdims=True), 1e-12)


class KoElectraONNXNER:
    def __init__(
        self,
        model_path: Path,
        tokenizer_path: Path,
        *,
        label_map_path: Optional[Path] = None,
        num_threads: int = 4,
        low_memory: bool = False,
        max_length: int = 256,
        stride: int = 224,
        min_confidence: float = 0.55,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing KoELECTRA NER ONNX model: {model_path}")
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Missing KoELECTRA tokenizer.json: {tokenizer_path}")

        opts = create_cpu_session_options(num_threads=num_threads, low_memory=True)
        self.session = ort.InferenceSession(
            str(model_path.resolve()),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        verify_ort_cpu_only(self.session)
        self.input_names = {inp.name for inp in self.session.get_inputs()}

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path.resolve()))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

        self.cls_id = self.tokenizer.token_to_id("[CLS]") or 2
        self.sep_id = self.tokenizer.token_to_id("[SEP]") or 3
        self.pad_id = self.tokenizer.token_to_id("[PAD]") or 0

        if label_map_path is not None and label_map_path.is_file():
            raw_map = json.loads(label_map_path.read_text(encoding="utf-8"))
            self.id2label = {int(k): str(v) for k, v in raw_map.items()}
        else:
            self.id2label = dict(ID2LABEL)

        self.max_length = int(max_length)
        self.stride = int(stride)
        self.min_confidence = float(min_confidence)

    def _run_windows_batch(self, windows: list[list[int]]) -> list[np.ndarray]:
        """Run batched ONNX inference on token ID windows and return per-window logits."""
        if not windows:
            return []
        max_len = max(len(w) for w in windows)
        bsz = len(windows)
        input_ids = np.full((bsz, max_len), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
        token_type_ids = np.zeros((bsz, max_len), dtype=np.int64)

        for r, ids in enumerate(windows):
            L = len(ids)
            input_ids[r, :L] = ids
            attention_mask[r, :L] = 1

        ort_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self.input_names:
            ort_inputs["token_type_ids"] = token_type_ids

        logits_batch = self.session.run(None, ort_inputs)[0]  # (B, T, C)
        return [logits_batch[r, : len(windows[r]), :] for r in range(bsz)]

    def predict(self, normalized_text: str) -> list[NERMatch]:
        """Run sliding-window KoELECTRA NER with center-distance logit merging."""
        if not normalized_text or not normalized_text.strip():
            return []

        enc = self.tokenizer.encode(normalized_text, add_special_tokens=False)
        full_ids = enc.ids
        full_offsets = enc.offsets
        n_toks = len(full_ids)
        if n_toks == 0:
            return []

        content_max = self.max_length - 2  # reserve [CLS] and [SEP]
        content_stride = min(self.stride, content_max)

        win_starts: list[int] = []
        win_token_lists: list[list[int]] = []
        pos = 0
        while pos < n_toks:
            end = min(n_toks, pos + content_max)
            win_starts.append(pos)
            win_token_lists.append([self.cls_id] + full_ids[pos:end] + [self.sep_id])
            if end == n_toks:
                break
            pos += content_stride

        # Run in mini-batches of 8 to keep peak RAM tight
        win_logits: list[np.ndarray] = []
        for i in range(0, len(win_token_lists), 8):
            win_logits.extend(self._run_windows_batch(win_token_lists[i: i + 8]))

        num_labels = win_logits[0].shape[-1]
        merged_logits = np.zeros((n_toks, num_labels), dtype=np.float32)
        best_dist = np.full(n_toks, -1, dtype=np.int32)

        # Keep logits from the window where each token is farthest from window boundaries
        for w_start, w_log in zip(win_starts, win_logits):
            content_log = w_log[1:-1]  # strip [CLS], [SEP]
            w_len = content_log.shape[0]
            for local_i in range(w_len):
                global_i = w_start + local_i
                dist_edge = min(local_i, w_len - 1 - local_i)
                # Edge of entire document gets max priority so start/end tokens are never downgraded
                if w_start == 0 and local_i < content_max // 2:
                    dist_edge = max(dist_edge, content_max // 2)
                if w_start + w_len == n_toks and local_i > w_len // 2:
                    dist_edge = max(dist_edge, content_max // 2)
                if dist_edge > best_dist[global_i]:
                    best_dist[global_i] = dist_edge
                    merged_logits[global_i] = content_log[local_i]

        probs = _softmax_2d(merged_logits)
        pred_ids = np.argmax(probs, axis=-1)
        pred_confs = probs[np.arange(n_toks), pred_ids]

        # BIO decoding into character spans
        raw_spans: list[tuple[str, int, int, list[float]]] = []
        cur_type: Optional[str] = None
        cur_start = 0
        cur_end = 0
        cur_confs: list[float] = []

        def flush() -> None:
            nonlocal cur_type, cur_confs
            if cur_type is not None and cur_end > cur_start:
                raw_spans.append((cur_type, cur_start, cur_end, list(cur_confs)))
            cur_type = None
            cur_confs = []

        for tok_i in range(n_toks):
            lbl = self.id2label.get(int(pred_ids[tok_i]), "O")
            c_start, c_end = full_offsets[tok_i]
            if c_end <= c_start:
                continue
            conf = float(pred_confs[tok_i])

            if lbl == "O":
                flush()
                continue

            prefix, etype = lbl.split("-", 1)
            if prefix == "B":
                flush()
                cur_type = etype
                cur_start = c_start
                cur_end = c_end
                cur_confs = [conf]
            elif prefix == "I":
                if cur_type == etype and c_start <= cur_end + 2:
                    cur_end = c_end
                    cur_confs.append(conf)
                else:
                    # Orphan I-tag: treat conservatively as start of span
                    flush()
                    cur_type = etype
                    cur_start = c_start
                    cur_end = c_end
                    cur_confs = [conf]

        flush()

        # Merge contiguous PERSON + ORG inside a single Hangul compound word
        # (e.g. '다온' [PERSON] + '에너지솔루션' [ORG] -> '다온에너지솔루션' [ORG])
        merged_raw_spans: list[tuple[str, int, int, list[float]]] = []
        idx = 0
        while idx < len(raw_spans):
            et, s, e, confs = raw_spans[idx]
            if (
                et == "PERSON"
                and idx + 1 < len(raw_spans)
                and raw_spans[idx + 1][0] == "ORG"
                and raw_spans[idx + 1][1] == e
                and e > s
                and "가" <= normalized_text[e - 1] <= "힣"
                and "가" <= normalized_text[e] <= "힣"
            ):
                _, _ns, ne, nconfs = raw_spans[idx + 1]
                merged_raw_spans.append(("ORG", s, ne, confs + nconfs))
                idx += 2
                continue
            merged_raw_spans.append((et, s, e, confs))
            idx += 1

        # Post-processing: trim punctuation & trailing Korean particles (never discard valid names)
        results: list[NERMatch] = []
        for etype, s, e, confs in merged_raw_spans:
            mean_conf = float(sum(confs) / max(1, len(confs)))
            if mean_conf < self.min_confidence:
                continue

            # Trim outer whitespace/punctuation without breaking balanced prefixes like (주)
            while s < e and normalized_text[s] in _PUNCT_STRIP:
                s += 1
            while e > s and normalized_text[e - 1] in _PUNCT_STRIP:
                e -= 1
            while s < e and normalized_text[s] in "([":
                closer = ")" if normalized_text[s] == "(" else "]"
                sub = normalized_text[s:e]
                if sub.count(normalized_text[s]) > sub.count(closer):
                    s += 1
                else:
                    break
            while e > s and normalized_text[e - 1] in ")]":
                opener = "(" if normalized_text[e - 1] == ")" else "["
                sub = normalized_text[s:e]
                if sub.count(normalized_text[e - 1]) > sub.count(opener):
                    e -= 1
                else:
                    break
            if e <= s:
                continue

            span_txt = normalized_text[s:e]
            if etype in ("PERSON", "ORG", "TITLE") and len(span_txt) >= 3:
                m_long = _LONG_JOSA_RE.search(span_txt)
                if m_long and m_long.start() >= 2:
                    e = s + m_long.start()
                    span_txt = normalized_text[s:e]
                elif etype == "PERSON" and len(span_txt) >= 4 and not span_txt.startswith(_COMPOUND_SURNAMES):
                    m_short = _SHORT_JOSA_RE.search(span_txt)
                    if m_short and m_short.start() >= 2:
                        e = s + m_short.start()
                        span_txt = normalized_text[s:e]
                elif etype == "TITLE" and len(span_txt) >= 3:
                    m_short = _SHORT_JOSA_RE.search(span_txt)
                    if m_short and m_short.start() >= 2:
                        e = s + m_short.start()
                        span_txt = normalized_text[s:e]

            # Sanity length bounds & structural guards
            if etype == "PERSON" and not (2 <= len(span_txt) <= 5):
                continue
            if len(span_txt) < 2:
                continue
            if not _passes_structural_sanity(etype, span_txt, normalized_text, s, e):
                continue

            tier = "TIER_1" if etype in TIER1_SET else "TIER_2"
            results.append(
                NERMatch(
                    entity_type=etype,
                    risk_tier=tier,
                    start=s,
                    end=e,
                    confidence=round(mean_conf, 4),
                )
            )

        return results
