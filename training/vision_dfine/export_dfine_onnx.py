"""Export Fine-Tuned D-FINE-N to FP32 ONNX + Verify Pure-CPU Parity & OOD Metrics.

Per finetuning_plan.md Section 4.3, keeps FP32 ONNX (~15.4 MB) to prevent
small-object bounding-box coordinate degradation (small stamps & distant plates),
verifies exact PyTorch vs ONNX CPU numeric parity, measures CPU latency, and
stages models/vision/dfine_n_pii.onnx + models/vision/dfine_label_map.json.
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

import cv2
import numpy as np
import torch
from transformers import DFineForObjectDetection

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detectors.vision.dfine_detector import DFineVisualDetector

CLASSES = ["STAMP", "SIGNATURE", "ID_CARD", "LICENSE_PLATE"]
ID2LABEL = {i: c for i, c in enumerate(CLASSES)}


def _iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, aa + ab - inter)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export D-FINE-N to FP32 ONNX and evaluate on CPU")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "training" / "checkpoints" / "dfine_n_pii")
    parser.add_argument("--ood-dir", type=Path, default=ROOT / "datasets" / "vision_eval_ood")
    parser.add_argument("--stage-dir", type=Path, default=ROOT / "models" / "vision")
    args = parser.parse_args()

    args.stage_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.stage_dir / "dfine_n_pii.onnx"
    label_map_path = args.stage_dir / "dfine_label_map.json"

    print(f"[EXPORT] Loading {args.checkpoint_dir} (eager attention)...")
    model = DFineForObjectDetection.from_pretrained(
        str(args.checkpoint_dir),
        attn_implementation="eager",
        use_kernels=False,
    ).eval().cpu()

    class _Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            out = self.m(pixel_values=pixel_values)
            return out.logits, out.pred_boxes

    dummy = torch.rand(1, 3, 640, 640, dtype=torch.float32)
    sample_img = args.ood_dir / "images" / "id_scene_0000.jpg"
    if sample_img.is_file():
        bgr0 = cv2.imread(str(sample_img), cv2.IMREAD_COLOR)
        rgb0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2RGB)
        real_inp = (cv2.resize(rgb0, (640, 640), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        real_inp = np.ascontiguousarray(real_inp)
    else:
        real_inp = dummy.numpy()

    with torch.no_grad():
        # Compute PyTorch reference BEFORE torch.onnx.export (tracing can mutate cached buffers)
        pt_logits, pt_boxes = _Wrap(model)(torch.from_numpy(real_inp))
        torch.onnx.export(
            _Wrap(model),
            (dummy,),
            str(onnx_path),
            input_names=["pixel_values"],
            output_names=["logits", "pred_boxes"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    # Fold constant FP64 position_embedding/anchor subgraphs into pure FP32/INT64 standard ONNX
    # so the exported model also runs cleanly in browser onnxruntime-web WASM.
    import onnx
    import onnxruntime as ort

    tmp_opt = onnx_path.with_suffix(".basic.onnx")
    opt_sess = ort.SessionOptions()
    opt_sess.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opt_sess.optimized_model_filepath = str(tmp_opt)
    ort.InferenceSession(str(onnx_path), sess_options=opt_sess, providers=["CPUExecutionProvider"])
    m_opt = onnx.load(str(tmp_opt))
    del m_opt.opset_import[:]
    op_imp = m_opt.opset_import.add()
    op_imp.domain = ""
    op_imp.version = 17
    onnx.checker.check_model(m_opt)
    onnx.save(m_opt, str(onnx_path))
    tmp_opt.unlink(missing_ok=True)

    shutil.copy2(args.checkpoint_dir / "label_map.json", label_map_path)
    print(f"[EXPORT] Staged {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")

    # Parity check against pure CPU ONNX Runtime on real OOD image
    det = DFineVisualDetector(onnx_path, label_map_path=label_map_path, num_threads=4)
    ort_l, ort_b = det.session.run(None, {det.input_name: real_inp})
    max_diff_l = float(np.max(np.abs(pt_logits.numpy() - ort_l)))
    max_diff_b = float(np.max(np.abs(pt_boxes.numpy() - ort_b)))
    print(f"[PARITY] PyTorch vs CPU ONNX max_diff_logits={max_diff_l:.6f}, max_diff_boxes={max_diff_b:.6f}")
    if max_diff_b > 1e-3:
        raise RuntimeError(f"ONNX export box drift too high: {max_diff_b}")

    # Full 400-image OOD benchmark on pure CPU ONNX Runtime
    coco = json.loads((args.ood_dir / "annotations.json").read_text(encoding="utf-8"))
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        x, y, bw, bh = a["bbox"]
        anns_by_img[a["image_id"]].append((ID2LABEL[a["category_id"]], [x, y, x + bw, y + bh]))

    stats = {c: {"tp": 0, "fp": 0, "fn": 0} for c in CLASSES}
    neg_total = neg_fp = 0
    lat_ms = []

    for img_meta in coco["images"]:
        bgr = cv2.imread(str(args.ood_dir / "images" / img_meta["file_name"]), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        preds = det.detect(bgr)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        gts = anns_by_img.get(img_meta["id"], [])
        if not gts:
            neg_total += 1
            if preds:
                neg_fp += 1
            for p in preds:
                stats[p.entity_type]["fp"] += 1
            continue

        used = set()
        for g_cls, g_box in gts:
            best_i = -1
            best_iou = 0.0
            for pi, p in enumerate(preds):
                if pi in used or p.entity_type != g_cls:
                    continue
                v = _iou(g_box, [p.x1, p.y1, p.x2, p.y2])
                if v > best_iou:
                    best_iou = v
                    best_i = pi
            if best_iou >= 0.50 and best_i >= 0:
                used.add(best_i)
                stats[g_cls]["tp"] += 1
            else:
                stats[g_cls]["fn"] += 1
        for pi, p in enumerate(preds):
            if pi not in used:
                stats[p.entity_type]["fp"] += 1

    per_cls = {}
    for c in CLASSES:
        tp, fp, fn = stats[c]["tp"], stats[c]["fp"], stats[c]["fn"]
        per_cls[c] = {
            "recall_pct": round((tp / max(1, tp + fn)) * 100.0, 2),
            "precision_pct": round((tp / max(1, tp + fp)) * 100.0, 2),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    report = {
        "model_path": str(onnx_path),
        "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "parity_max_diff_boxes": round(max_diff_b, 7),
        "cpu_avg_ms": round(statistics.mean(lat_ms), 2),
        "cpu_p95_ms": round(sorted(lat_ms)[int(0.95 * len(lat_ms))], 2),
        "hard_neg_fp_images": f"{neg_fp}/{neg_total}",
        "per_class": per_cls,
    }
    out_rep = ROOT / "training" / "onnx_compare" / "dfine_onnx_ood_report.json"
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PURE CPU ONNX D-FINE-N OOD 400-IMAGE REPORT ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
