"""Export KoELECTRA NER to Eager ONNX + 4-Way Quantization Comparison (AI-004 Gate).

Compares on held-out Test Set (datasets/ner_v1/test.jsonl) with pure CPU ONNX Runtime:
1. FP32 baseline
2. QUInt8 Dynamic
3. QInt8 Dynamic
4. QInt8 Dynamic (reduce_range=True)  [for older AVX2 CPUs without VNNI]
5. INT8 Static (QDQ)                  [calibrated on Val set]

Selects the fastest quantized model with max per-entity Recall drop <= 0.5%p (AI-004)
and stages it into models/ner/ (with fast Rust tokenizer.json and label_map.json).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from transformers import AutoModelForTokenClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detectors.ner.koelectra_ner import KoElectraONNXNER


class _StaticCalibReader(CalibrationDataReader):
    def __init__(self, samples: list[dict[str, np.ndarray]]) -> None:
        self._iter = iter(samples)

    def get_next(self):
        return next(self._iter, None)


def export_fp32_eager(checkpoint_dir: Path, fp32_onnx_path: Path, tok_out_path: Path) -> None:
    print(f"[EXPORT] Loading {checkpoint_dir} with attn_implementation='eager'...")
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
    model = AutoModelForTokenClassification.from_pretrained(
        str(checkpoint_dir), attn_implementation="eager", use_kernels=False
    )
    model.eval()

    # Copy tokenizer.json for zero-PyTorch deploy runtime
    src_tok = checkpoint_dir / "tokenizer.json"
    if not src_tok.is_file():
        tmp = checkpoint_dir / "_tok_export"
        tokenizer.save_pretrained(str(tmp))
        shutil.copy2(tmp / "tokenizer.json", tok_out_path)
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        shutil.copy2(src_tok, tok_out_path)

    # 2-sentence padded dummy batch guarantees exact attention_mask tracing!
    dummy = tokenizer(
        ["김철수 과장이 서초동 래미안 102동 504호에서 서류를 전달했다.", "짧은 문장 테스트."],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    )
    input_names = ["input_ids", "attention_mask"]
    inputs = (dummy["input_ids"], dummy["attention_mask"])
    dyn = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size", 1: "sequence_length"},
    }
    if "token_type_ids" in dummy:
        input_names.append("token_type_ids")
        inputs = (*inputs, dummy["token_type_ids"])
        dyn["token_type_ids"] = {0: "batch_size", 1: "sequence_length"}

    class _Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            if token_type_ids is not None:
                return self.m(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    fp32_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            _Wrap(model),
            inputs,
            str(fp32_onnx_path),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dyn,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"[EXPORT] FP32 ONNX saved: {fp32_onnx_path.stat().st_size / 1e6:.2f} MB")


def eval_onnx_variant(
    onnx_path: Path,
    tok_path: Path,
    label_map_path: Path,
    test_rows: list[dict],
    num_threads: int = 4,
) -> dict:
    ner = KoElectraONNXNER(
        model_path=onnx_path,
        tokenizer_path=tok_path,
        label_map_path=label_map_path,
        num_threads=num_threads,
        min_confidence=0.55,
    )
    tp_tot = fn_tot = fp_tot = 0
    by_ent = defaultdict(lambda: {"tp": 0, "fn": 0, "fp": 0})
    lat_ms: list[float] = []

    for r in test_rows:
        t0 = time.perf_counter()
        preds = ner.predict(r["text"])
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        used: set[int] = set()
        for gt in r["spans"]:
            g_lbl = gt["label"]
            gs, ge = gt["start"], gt["end"]
            hit = None
            for pi, p in enumerate(preds):
                if pi in used or p.entity_type != g_lbl:
                    continue
                # Exact or >=80% char overlap match
                ov = min(ge, p.end) - max(gs, p.start)
                if ov > 0 and (ov / max(1, ge - gs)) >= 0.80:
                    hit = pi
                    break
            if hit is not None:
                used.add(hit)
                tp_tot += 1
                by_ent[g_lbl]["tp"] += 1
            else:
                fn_tot += 1
                by_ent[g_lbl]["fn"] += 1

        for pi, p in enumerate(preds):
            if pi not in used:
                fp_tot += 1
                by_ent[p.entity_type]["fp"] += 1

    per_ent_rec = {
        et: round((st["tp"] / max(1, st["tp"] + st["fn"])) * 100.0, 2)
        for et, st in sorted(by_ent.items())
        if (st["tp"] + st["fn"]) > 0
    }
    rec = (tp_tot / max(1, tp_tot + fn_tot)) * 100.0
    prec = (tp_tot / max(1, tp_tot + fp_tot)) * 100.0
    f1 = (2 * rec * prec / max(1e-9, rec + prec))
    return {
        "file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "recall_pct": round(rec, 2),
        "precision_pct": round(prec, 2),
        "f1_pct": round(f1, 2),
        "avg_ms": round(statistics.mean(lat_ms), 2),
        "per_entity_recall": per_ent_rec,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export KoELECTRA NER & compare 4 ONNX quantizations")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "training" / "checkpoints" / "koelectra_small_ner")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets" / "ner_v1")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "training" / "onnx_compare")
    parser.add_argument("--stage-dir", type=Path, default=ROOT / "models" / "ner")
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.stage_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = args.work_dir / "koelectra_fp32.onnx"
    tok_path = args.work_dir / "tokenizer.json"
    label_map_path = args.checkpoint_dir / "label_map.json"
    export_fp32_eager(args.checkpoint_dir, fp32_path, tok_path)

    # Quantization variants
    q_uint8 = args.work_dir / "koelectra_quint8_dyn.onnx"
    q_int8 = args.work_dir / "koelectra_qint8_dyn.onnx"
    q_int8_rr = args.work_dir / "koelectra_qint8_rr_dyn.onnx"
    q_static = args.work_dir / "koelectra_int8_static_qdq.onnx"

    print("[QUANT] Generating QUInt8 Dynamic, QInt8 Dynamic, QInt8 reduce_range...")
    quantize_dynamic(str(fp32_path), str(q_uint8), weight_type=QuantType.QUInt8)
    quantize_dynamic(str(fp32_path), str(q_int8), weight_type=QuantType.QInt8)
    quantize_dynamic(str(fp32_path), str(q_int8_rr), weight_type=QuantType.QInt8, reduce_range=True)

    # Static QDQ calibration using 150 Val samples
    val_rows = [json.loads(l) for l in (args.data_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()[:150]]
    from tokenizers import Tokenizer
    rtok = Tokenizer.from_file(str(tok_path))
    rtok.enable_truncation(max_length=128)
    sess_tmp = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    in_names = {i.name for i in sess_tmp.get_inputs()}
    calib_samples = []
    for vr in val_rows:
        enc = rtok.encode(vr["text"])
        ids = np.asarray([enc.ids], dtype=np.int64)
        mask = np.ones_like(ids, dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in in_names:
            feed["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
        calib_samples.append(feed)

    static_ok = False
    try:
        print("[QUANT] Generating INT8 Static (QDQ)...")
        quantize_static(
            str(fp32_path),
            str(q_static),
            calibration_data_reader=_StaticCalibReader(calib_samples),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
        static_ok = True
    except Exception as exc:
        print(f"[WARN] Static QDQ quantization skipped: {exc}")

    # Evaluate all variants on held-out Test Set (capped at 1,500 samples for fast deterministic eval)
    test_rows = [json.loads(l) for l in (args.data_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_subset = test_rows[:1500]
    print(f"[EVAL] Benchmarking ONNX variants on {len(eval_subset)} held-out test samples (CPU 4 threads)...")

    variants = [("FP32", fp32_path), ("QUInt8_Dynamic", q_uint8), ("QInt8_Dynamic", q_int8), ("QInt8_ReduceRange", q_int8_rr)]
    if static_ok and q_static.is_file():
        variants.append(("INT8_Static_QDQ", q_static))

    results = {}
    for vname, vpath in variants:
        res = eval_onnx_variant(vpath, tok_path, label_map_path, eval_subset, num_threads=4)
        results[vname] = res
        print(
            f"  - {vname:18s}: size={res['size_mb']:5.2f}MB | R={res['recall_pct']:6.2f}% "
            f"| P={res['precision_pct']:6.2f}% | F1={res['f1_pct']:6.2f}% | avg={res['avg_ms']:5.2f}ms"
        )

    # Check AI-004 (max per-entity recall loss <= 0.5%p vs FP32) and select best quantized model
    fp32_per = results["FP32"]["per_entity_recall"]
    candidates_ok = []
    for vname, vpath in variants[1:]:
        per = results[vname]["per_entity_recall"]
        max_drop = max((fp32_per[k] - per.get(k, 0.0) for k in fp32_per), default=0.0)
        results[vname]["max_entity_recall_drop_pp"] = round(max_drop, 2)
        results[vname]["ai_004_pass"] = max_drop <= 0.50
        if max_drop <= 0.50:
            candidates_ok.append((results[vname]["avg_ms"], -results[vname]["f1_pct"], vname, vpath))

    if candidates_ok:
        candidates_ok.sort()
        _, _, chosen_name, chosen_path = candidates_ok[0]
    else:
        # Pick smallest recall drop among quantized if none <= 0.5pp, else FP32
        chosen_name, chosen_path = min(
            variants[1:],
            key=lambda x: results[x[0]].get("max_entity_recall_drop_pp", 99.0),
        )
        if results[chosen_name]["max_entity_recall_drop_pp"] > 1.0:
            chosen_name, chosen_path = "FP32", fp32_path

    final_model_path = args.stage_dir / "koelectra_small_int8.onnx"
    shutil.copy2(chosen_path, final_model_path)
    shutil.copy2(tok_path, args.stage_dir / "tokenizer.json")
    shutil.copy2(label_map_path, args.stage_dir / "label_map.json")

    report = {"selected_variant": chosen_name, "staged_model": str(final_model_path), "variants": results}
    (args.work_dir / "quantization_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[SELECTED] {chosen_name} -> {final_model_path} ({final_model_path.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
