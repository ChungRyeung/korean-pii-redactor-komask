"""Apples-to-Apples Benchmark: Phase 1 Native Baseline vs Stage 4 Full Fine-Tuned Stack.

Runs 100% offline in pure-CPU venv_deploy on datasets/vision_eval_ood (400 OOD images:
165 STAMP, 158 SIGNATURE, 88 ID_CARD, 98 LICENSE_PLATE, 80 Hard-Negative clean images):
1. Native Baseline (enable_ner=False, enable_dfine=False): RapidOCR + YuNet + zxing-cpp + Rules + Native E5
2. Full Fine-Tuned Stack (enable_ner=True, enable_dfine=True): + KoELECTRA-small INT8 + D-FINE-N FP32
Saves redacted visual comparison samples & JSON report.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.orchestrator.pipeline import LocalPIIPipeline

CLASSES = ["STAMP", "SIGNATURE", "ID_CARD", "LICENSE_PLATE"]
ID2LABEL = {i: c for i, c in enumerate(CLASSES)}
OOD_DIR = ROOT / "datasets" / "vision_eval_ood"


def _iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, aa + ab - inter)


def _cand_xyxy(cand) -> list[float] | None:
    if not cand.resolved_spans:
        return None
    poly = cand.resolved_spans[0].polygon
    if not poly:
        return None
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


def eval_visual_ood(pipe: LocalPIIPipeline, *, label: str, save_samples_dir: Path | None = None) -> dict:
    coco = json.loads((OOD_DIR / "annotations.json").read_text(encoding="utf-8"))
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        x, y, bw, bh = a["bbox"]
        anns_by_img[a["image_id"]].append((ID2LABEL[a["category_id"]], [x, y, x + bw, y + bh]))

    proc = psutil.Process(os.getpid())
    peak_ram = int(proc.memory_info().rss / (1024 * 1024))
    stats = {c: {"tp": 0, "fp": 0, "fn": 0} for c in CLASSES}
    neg_total = neg_visual_fp = 0
    vis_lat_ms = []

    sample_targets = {"doc_stamp_0000.jpg", "doc_sig_0000.jpg", "id_scene_0000.jpg", "plate_scene_0000.jpg"}

    for img_meta in coco["images"]:
        img_path = OOD_DIR / "images" / img_meta["file_name"]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)

        t0 = time.perf_counter()
        vis_preds: list[tuple[str, list[float], float]] = []
        if pipe.dfine is not None:
            for vb in pipe.dfine.detect(bgr):
                vis_preds.append((vb.entity_type, [vb.x1, vb.y1, vb.x2, vb.y2], vb.score))
        vis_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        gts = anns_by_img.get(img_meta["id"], [])
        if not gts:
            neg_total += 1
            if vis_preds:
                neg_visual_fp += 1
            for p_cls, _, _ in vis_preds:
                stats[p_cls]["fp"] += 1
        else:
            used = set()
            for g_cls, g_box in gts:
                best_i = -1
                best_v = 0.0
                for pi, (p_cls, p_box, _) in enumerate(vis_preds):
                    if pi in used or p_cls != g_cls:
                        continue
                    v = _iou(g_box, p_box)
                    if v > best_v:
                        best_v = v
                        best_i = pi
                if best_v >= 0.50 and best_i >= 0:
                    used.add(best_i)
                    stats[g_cls]["tp"] += 1
                else:
                    stats[g_cls]["fn"] += 1
            for pi, (p_cls, _, _) in enumerate(vis_preds):
                if pi not in used:
                    stats[p_cls]["fp"] += 1

        if save_samples_dir is not None and img_meta["file_name"] in sample_targets:
            save_samples_dir.mkdir(parents=True, exist_ok=True)
            pipe.process_file(img_path, save_samples_dir, policy_profile="STANDARD", auto_approve_reviews_for_benchmark=True)

        peak_ram = max(peak_ram, int(proc.memory_info().rss / (1024 * 1024)))

    per_cls = {}
    tot_tp = tot_fp = tot_fn = 0
    for c in CLASSES:
        tp, fp, fn = stats[c]["tp"], stats[c]["fp"], stats[c]["fn"]
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        per_cls[c] = {
            "recall_pct": round((tp / max(1, tp + fn)) * 100.0, 2),
            "precision_pct": round((tp / max(1, tp + fp)) * 100.0, 2),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    return {
        "mode": label,
        "overall_recall_pct": round((tot_tp / max(1, tot_tp + tot_fn)) * 100.0, 2),
        "overall_precision_pct": round((tot_tp / max(1, tot_tp + tot_fp)) * 100.0, 2) if (tot_tp + tot_fp) > 0 else 0.0,
        "tp_fn_fp": f"{tot_tp}/{tot_fn}/{tot_fp}",
        "hard_neg_fp_images": f"{neg_visual_fp}/{neg_total}",
        "dfine_avg_ms": round(statistics.mean(vis_lat_ms), 2),
        "dfine_p95_ms": round(sorted(vis_lat_ms)[int(0.95 * len(vis_lat_ms))], 2),
        "peak_ram_mb": peak_ram,
        "per_class": per_cls,
    }


def eval_e2e_redaction_coverage(pipe: LocalPIIPipeline, out_dir: Path, per_kind: int = 8) -> dict:
    """Run full E2E process_file on OOD scenes and measure actual pixel redaction coverage inside GT boxes."""
    coco = json.loads((OOD_DIR / "annotations.json").read_text(encoding="utf-8"))
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        x, y, bw, bh = a["bbox"]
        anns_by_img[a["image_id"]].append((ID2LABEL[a["category_id"]], [int(x), int(y), int(x + bw), int(y + bh)]))

    by_kind_imgs: dict[str, list[dict]] = defaultdict(list)
    for m in coco["images"]:
        by_kind_imgs[m["scene_kind"]].append(m)

    out_dir.mkdir(parents=True, exist_ok=True)
    results_by_cls: dict[str, list[float]] = defaultdict(list)
    e2e_ms: list[float] = []
    v_pass = 0
    total_files = 0
    hn_false_black = 0
    hn_total = 0

    for kind in ("doc_stamp", "doc_sig", "id_scene", "plate_scene", "hn_doc", "hn_street"):
        for img_meta in by_kind_imgs[kind][:per_kind]:
            src = OOD_DIR / "images" / img_meta["file_name"]
            t0 = time.perf_counter()
            res = pipe.process_file(src, out_dir, policy_profile="STANDARD", auto_approve_reviews_for_benchmark=True)
            e2e_ms.append((time.perf_counter() - t0) * 1000.0)
            total_files += 1
            if res.audit.final_status == "COMPLETED" and all(v in ("PASS", "SKIP") for v in res.audit.validation_results.values()):
                v_pass += 1

            gts = anns_by_img.get(img_meta["id"], [])
            if res.output_path and res.output_path.is_file():
                out_bgr = cv2.imread(str(res.output_path), cv2.IMREAD_COLOR)
            else:
                out_bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)

            if not gts:
                hn_total += 1
                if any("VISION_DFINE" in c.detectors and c.decision == "REDACT" for c in res.candidates):
                    hn_false_black += 1
            else:
                for g_cls, (x1, y1, x2, y2) in gts:
                    crop = out_bgr[max(0, y1): max(1, y2), max(0, x1): max(1, x2)]
                    # Pure black redaction pixels (R<=2, G<=2, B<=2)
                    black_frac = float(np.mean(np.all(crop <= 2, axis=-1))) * 100.0
                    results_by_cls[g_cls].append(black_frac)

    return {
        "files_tested": total_files,
        "v1_v7_pass": f"{v_pass}/{total_files}",
        "avg_e2e_ms": round(statistics.mean(e2e_ms), 1),
        "p95_e2e_ms": round(sorted(e2e_ms)[int(0.95 * len(e2e_ms))], 1),
        "hn_visual_fp_files": f"{hn_false_black}/{hn_total}",
        "avg_gt_box_redacted_pct": {
            c: round(statistics.mean(vals), 2) if vals else 0.0 for c, vals in sorted(results_by_cls.items())
        },
        "boxes_fully_masked_ge80pct": {
            c: f"{sum(1 for v in vals if v >= 80.0)}/{len(vals)}" for c, vals in sorted(results_by_cls.items())
        },
    }


def main() -> int:
    print("=== Comparing Native Baseline vs Stage 4 Full Stack on 400 OOD Visual Images ===")
    pipe_native = LocalPIIPipeline(
        ROOT,
        execution_mode="STANDARD",
        num_threads=4,
        enable_e5=True,
        enable_ner=False,
        enable_dfine=False,
        verify_signed_manifest=(ROOT / "models" / "manifest.sig").is_file(),
        ephemeral_dir=ROOT / ".localpii_ephemeral",
    )
    res_native = eval_visual_ood(pipe_native, label="phase1_native_baseline")
    e2e_native = eval_e2e_redaction_coverage(pipe_native, OOD_DIR / "out_e2e_native", per_kind=8)

    pipe_full = LocalPIIPipeline(
        ROOT,
        execution_mode="STANDARD",
        num_threads=4,
        enable_e5=True,
        enable_ner=True,
        enable_dfine=True,
        verify_signed_manifest=(ROOT / "models" / "manifest.sig").is_file(),
        ephemeral_dir=ROOT / ".localpii_ephemeral",
    )
    res_full = eval_visual_ood(
        pipe_full,
        label="stage4_full_finetuned",
        save_samples_dir=OOD_DIR / "out_redacted_samples",
    )
    e2e_full = eval_e2e_redaction_coverage(pipe_full, OOD_DIR / "out_e2e_stage4", per_kind=8)

    out = {
        "native_baseline": {"visual_400": res_native, "e2e_48_files": e2e_native},
        "stage4_full_finetuned": {"visual_400": res_full, "e2e_48_files": e2e_full},
    }
    out_p = OOD_DIR / "visual_comparison_report.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
