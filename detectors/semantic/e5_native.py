"""Pure CPU ONNX Runtime + Rust Tokenizers + NumPy Native E5 Verifier.

Zero PyTorch / Transformers dependency (PKG-001 compliant).
Supports:
- Track A: Context-window [ENTITY] masking vs positive/negative anchor cosine similarity
- Track B: 1~2 sentence sliding chunk narrative sensitive info detection (6 categories)
  with length-sorted dynamic batching, max_length=128, and boilerplate sentence caching.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from core.policy.engine import ContextEvidence
from core.security.cpu_guard import create_cpu_session_options, verify_ort_cpu_only
from core.security.manifest import sha256_file

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。\n])\s+")


@dataclass(slots=True)
class TrackBHit:
    category: str
    start: int
    end: int
    text: str
    pos_score: float
    neg_score: float
    margin: float


class NativeE5SemanticVerifier:
    def __init__(
        self,
        model_path: Path,
        tokenizer_path: Path,
        anchors_npy_path: Path,
        anchors_meta_path: Path,
        *,
        num_threads: int = 4,
        low_memory: bool = False,
        verify_anchor_model_hash: bool = True,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing E5 ONNX model: {model_path}")
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Missing E5 tokenizer.json: {tokenizer_path}")
        if not anchors_npy_path.is_file() or not anchors_meta_path.is_file():
            raise FileNotFoundError("Missing E5 anchors.npy or anchors_meta.json")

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

        self.anchors: np.ndarray = np.load(str(anchors_npy_path.resolve())).astype(np.float32)
        self.meta: dict = json.loads(anchors_meta_path.read_text(encoding="utf-8"))

        if verify_anchor_model_hash:
            expected_sha = self.meta.get("model_sha256")
            if expected_sha and expected_sha != sha256_file(model_path):
                raise RuntimeError("anchors_meta.json model_sha256 does not match loaded E5 ONNX model")

        self.query_prefix: str = self.meta.get("query_prefix", "query: ")
        self.passage_prefix: str = self.meta.get("passage_prefix", "passage: ")

        # Pre-index anchor rows by (track, entity_type, polarity)
        self._track_a_pos: dict[str, np.ndarray] = {}
        self._track_a_neg: dict[str, np.ndarray] = {}
        self._track_b_pos: dict[str, np.ndarray] = {}
        self._track_b_neg: Optional[np.ndarray] = None

        grouped_a_pos: dict[str, list[int]] = {}
        grouped_a_neg: dict[str, list[int]] = {}
        grouped_b_pos: dict[str, list[int]] = {}
        grouped_b_neg: list[int] = []

        for entry in self.meta.get("entries", []):
            idx = int(entry["index"])
            track = entry["track"]
            etype = entry["entity_type"]
            pol = entry["polarity"]
            if track == "TRACK_A":
                if pol == "POS":
                    grouped_a_pos.setdefault(etype, []).append(idx)
                else:
                    grouped_a_neg.setdefault(etype, []).append(idx)
            elif track == "TRACK_B":
                if pol == "POS":
                    grouped_b_pos.setdefault(etype, []).append(idx)
                else:
                    grouped_b_neg.append(idx)

        for k, idxs in grouped_a_pos.items():
            self._track_a_pos[k] = self.anchors[idxs]
        for k, idxs in grouped_a_neg.items():
            self._track_a_neg[k] = self.anchors[idxs]
        for k, idxs in grouped_b_pos.items():
            self._track_b_pos[k] = self.anchors[idxs]
        if grouped_b_neg:
            self._track_b_neg = self.anchors[grouped_b_neg]

        # Per-document / per-session boilerplate sentence embedding cache
        self._embed_cache: dict[str, np.ndarray] = {}

    def encode_texts(
        self,
        texts: list[str],
        *,
        is_query: bool = True,
        max_length: int = 128,
        batch_size: int = 16,
    ) -> np.ndarray:
        """Encode strings with length-sorted dynamic batching & hash cache."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        prefix = self.query_prefix if is_query else self.passage_prefix
        prefixed = [f"{prefix}{t}" for t in texts]

        # Check cache first
        results: list[Optional[np.ndarray]] = [None] * len(prefixed)
        uncached_indices: list[int] = []
        uncached_keys: list[str] = []
        uncached_texts: list[str] = []

        for i, ptxt in enumerate(prefixed):
            hkey = hashlib.blake2b(ptxt.encode("utf-8"), digest_size=12).hexdigest()
            cached = self._embed_cache.get(hkey)
            if cached is not None:
                results[i] = cached
            else:
                uncached_indices.append(i)
                uncached_keys.append(hkey)
                uncached_texts.append(ptxt)

        if uncached_texts:
            self.tokenizer.enable_truncation(max_length=max_length)
            encodings = self.tokenizer.encode_batch(uncached_texts)

            # Sort by token length to minimize padding waste in dynamic mini-batches
            order = sorted(range(len(encodings)), key=lambda k: len(encodings[k].ids))

            for start in range(0, len(order), batch_size):
                batch_ord = order[start: start + batch_size]
                max_len = max(len(encodings[k].ids) for k in batch_ord)
                bsz = len(batch_ord)

                input_ids = np.zeros((bsz, max_len), dtype=np.int64)
                attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
                token_type_ids = np.zeros((bsz, max_len), dtype=np.int64)

                for row_i, k in enumerate(batch_ord):
                    ids = encodings[k].ids
                    L = len(ids)
                    input_ids[row_i, :L] = ids
                    attention_mask[row_i, :L] = 1

                ort_inputs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                }
                if "token_type_ids" in self.input_names:
                    ort_inputs["token_type_ids"] = token_type_ids

                outputs = self.session.run(None, ort_inputs)
                last_hidden = outputs[0]  # (B, T, D)

                mask_f = attention_mask[:, :, None].astype(np.float32)
                summed = (last_hidden * mask_f).sum(axis=1)
                counts = np.maximum(mask_f.sum(axis=1), 1e-9)
                pooled = summed / counts

                norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                normed = (pooled / np.maximum(norms, 1e-12)).astype(np.float32)

                for row_i, k in enumerate(batch_ord):
                    vec = normed[row_i]
                    orig_idx = uncached_indices[k]
                    results[orig_idx] = vec
                    if len(self._embed_cache) < 4096:
                        self._embed_cache[uncached_keys[k]] = vec

        return np.vstack([r for r in results if r is not None])

    def build_masked_context(self, text: str, start: int, end: int, window: int = 50) -> str:
        left = text[max(0, start - window): start]
        right = text[end: min(len(text), end + window)]
        return f"{left}[ENTITY]{right}".strip()

    def score_track_a_batch(
        self,
        items: list[tuple[str, str]],
    ) -> list[ContextEvidence]:
        """Score list of (entity_type, masked_context_text) -> list[ContextEvidence]."""
        if not items:
            return []
        contexts = [ctx for _, ctx in items]
        vecs = self.encode_texts(contexts, is_query=True, max_length=128)
        evidences: list[ContextEvidence] = []

        for (etype, _ctx), vec in zip(items, vecs):
            pos_bank = self._track_a_pos.get(etype, self._track_a_pos.get("DEFAULT_TIER2"))
            neg_bank = self._track_a_neg.get(etype, self._track_a_neg.get("DEFAULT_TIER2"))
            if pos_bank is None or neg_bank is None:
                evidences.append(ContextEvidence(mode="NONE"))
                continue
            s_pos = float(np.max(pos_bank @ vec))
            s_neg = float(np.max(neg_bank @ vec))
            evidences.append(ContextEvidence(pos_score=s_pos, neg_score=s_neg, mode="DUAL_ANCHOR"))

        return evidences

    def scan_track_b(
        self,
        normalized_text: str,
        *,
        tau_pos: float = 0.835,
        tau_neg: float = 0.815,
        margin: float = 0.03,
        min_chars: int = 12,
        max_length: int = 128,
    ) -> list[TrackBHit]:
        """Scan 1-sentence chunks for narrative sensitive info (Tier-3, 6 categories)."""
        if not self._track_b_pos or not normalized_text.strip():
            return []

        # Build sentence spans with exact offsets
        spans: list[tuple[int, int, str]] = []
        cursor = 0
        for part in _SENT_SPLIT_RE.split(normalized_text):
            cleaned = part.strip()
            if not cleaned:
                continue
            pos = normalized_text.find(cleaned, cursor)
            if pos == -1:
                continue
            end = pos + len(cleaned)
            cursor = end
            if len(cleaned) >= min_chars:
                spans.append((pos, end, cleaned))

        if not spans:
            return []

        vecs = self.encode_texts([s[2] for s in spans], is_query=True, max_length=max_length)
        hits: list[TrackBHit] = []

        for (start, end, sent_txt), vec in zip(spans, vecs):
            best_cat = ""
            best_pos = -1.0
            for cat, bank in self._track_b_pos.items():
                sc = float(np.max(bank @ vec))
                if sc > best_pos:
                    best_pos = sc
                    best_cat = cat

            neg_sc = float(np.max(self._track_b_neg @ vec)) if self._track_b_neg is not None else 0.0
            delta = best_pos - neg_sc

            if best_pos >= tau_pos and delta >= margin and not (neg_sc >= tau_neg and delta < margin):
                hits.append(
                    TrackBHit(
                        category=best_cat,
                        start=start,
                        end=end,
                        text=sent_txt,
                        pos_score=best_pos,
                        neg_score=neg_sc,
                        margin=delta,
                    )
                )

        return hits
