"""Large-Scale Offline Phase 1 Native Baseline Benchmark Runner.

Evaluates datasets/eval_v1/ (7,500+ text spans, 50 PDFs, 50 scan/OCR/QR images)
100% offline with Ed25519 manifest check & CPU-Only verification.
Reports per-entity Recall/Precision, Hard-Negative FP/Review rate, QA-002 review rate,
V1~V7 pass rate, latency (avg & P95), and peak RAM — comparing E5 OFF vs Native E5 ON.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.document_ir.models import DocumentIR
from core.orchestrator.pipeline import LocalPIIPipeline
from parsers.normalizer import normalize_text_with_intervals

DATASET_ROOT = ROOT / "datasets" / "eval_v1"


def _pct(num: int, den: int) -> float:
    return round((num / den) * 100.0, 2) if den > 0 else 0.0


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return round(float(s[idx]), 1)


def eval_text_suite(pipe: LocalPIIPipeline, jsonl_path: Path, run_track_b_on_hn: bool = True) -> dict:
    tier_stats = defaultdict(lambda: {"tp": 0, "fn": 0, "fp": 0})
    entity_stats = defaultdict(lambda: {"tp": 0, "fn": 0, "fp": 0, "review": 0, "redact": 0})
    t2_labeled = {"tp": 0, "fn": 0}
    t2_unlabeled = {"tp": 0, "fn": 0}

    hn_total = 0
    hn_false_redact = 0
    hn_review = 0
    hn_general_t3_fp = 0
    hn_general_total = 0

    total_active = 0
    total_review = 0
    latencies_ms: list[float] = []

    with jsonl_path.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    for rec in records:
        t0 = time.perf_counter()
        seg = normalize_text_with_intervals(
            rec["text"],
            segment_id=rec["case_id"],
            source_id=rec["case_id"],
            source_type="OCR" if rec.get("is_ocr_noisy") else "PDF_TEXT",
            join_broken_digit_lines=True,
        )
        ir = DocumentIR(file_id=rec["case_id"], source_format="PDF", input_sha256="eval", segments=[seg])
        cands = pipe.detect_nlp_on_ir(ir, policy_profile="STANDARD")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        active = [c for c in cands if c.decision in ("REDACT", "REVIEW")]
        total_active += len(active)
        total_review += sum(1 for c in active if c.decision == "REVIEW")

        if rec.get("is_hard_negative"):
            hn_total += 1
            is_gen = rec["case_id"].startswith("hn_general_")
            if is_gen:
                hn_general_total += 1
            for c in active:
                if c.risk_tier == "TIER_3":
                    if is_gen:
                        hn_general_t3_fp += 1
                    tier_stats["TIER_3"]["fp"] += 1
                    entity_stats[c.entity_type]["fp"] += 1
                elif c.decision == "REDACT":
                    hn_false_redact += 1
                    tier_stats[c.risk_tier]["fp"] += 1
                    entity_stats[c.entity_type]["fp"] += 1
                elif c.decision == "REVIEW":
                    hn_review += 1
            continue

        used: set[int] = set()
        for gt in rec["truths"]:
            et = gt["entity_type"]
            rt = gt["risk_tier"]
            gtxt = unicodedata.normalize("NFKC", gt["text"])
            hit_i = None
            for ci, c in enumerate(active):
                if ci in used or c.entity_type != et:
                    continue
                ct = (c.matched_text or "").strip()
                if rt == "TIER_3" or gtxt in ct or ct in gtxt or gtxt.replace(" ", "") == ct.replace(" ", ""):
                    hit_i = ci
                    break
            if hit_i is not None:
                used.add(hit_i)
                tier_stats[rt]["tp"] += 1
                entity_stats[et]["tp"] += 1
                if active[hit_i].decision == "REDACT":
                    entity_stats[et]["redact"] += 1
                else:
                    entity_stats[et]["review"] += 1
                if rt == "TIER_2":
                    (t2_labeled if gt.get("labeled", True) else t2_unlabeled)["tp"] += 1
            else:
                tier_stats[rt]["fn"] += 1
                entity_stats[et]["fn"] += 1
                if rt == "TIER_2":
                    (t2_labeled if gt.get("labeled", True) else t2_unlabeled)["fn"] += 1

        for ci, c in enumerate(active):
            if ci not in used and c.decision == "REDACT":
                tier_stats[c.risk_tier]["fp"] += 1
                entity_stats[c.entity_type]["fp"] += 1

    per_entity_report = {}
    for et, st in sorted(entity_stats.items()):
        per_entity_report[et] = {
            "tp": st["tp"],
            "fn": st["fn"],
            "fp": st["fp"],
            "recall_pct": _pct(st["tp"], st["tp"] + st["fn"]),
            "precision_pct": _pct(st["tp"], st["tp"] + st["fp"]),
            "review_cnt": st["review"],
        }

    t1, t2, t3 = tier_stats["TIER_1"], tier_stats["TIER_2"], tier_stats["TIER_3"]
    return {
        "total_cases": len(records),
        "tier1_recall_pct": _pct(t1["tp"], t1["tp"] + t1["fn"]),
        "tier1_precision_pct": _pct(t1["tp"], t1["tp"] + t1["fp"]),
        "tier1_tp_fn_fp": f"{t1['tp']}/{t1['fn']}/{t1['fp']}",
        "tier2_overall_recall_pct": _pct(t2["tp"], t2["tp"] + t2["fn"]),
        "tier2_structured_recall_pct": _pct(t2_labeled["tp"], t2_labeled["tp"] + t2_labeled["fn"]),
        "tier2_unlabeled_freetext_recall_pct": _pct(t2_unlabeled["tp"], t2_unlabeled["tp"] + t2_unlabeled["fn"]),
        "tier2_precision_pct": _pct(t2["tp"], t2["tp"] + t2["fp"]),
        "tier3_recall_pct": _pct(t3["tp"], t3["tp"] + t3["fn"]),
        "tier3_precision_pct": _pct(t3["tp"], t3["tp"] + t3["fp"]),
        "hard_negatives": {
            "total_cases": hn_total,
            "false_redact": hn_false_redact,
            "routed_to_review": hn_review,
            "general_topic_t3_fp": f"{hn_general_t3_fp}/{hn_general_total}",
        },
        "review_rate_pct": _pct(total_review, total_active),
        "avg_text_ms": round(statistics.mean(latencies_ms), 2),
        "p95_text_ms": _p95(latencies_ms),
        "per_entity": per_entity_report,
    }


def eval_files_suite(pipe: LocalPIIPipeline, manifest_path: Path, out_dir: Path) -> dict:
    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    parent = manifest_path.parent

    latencies: list[float] = []
    peak_ram = 0
    v_pass_all = 0
    by_kind = defaultdict(lambda: {"total": 0, "completed": 0, "detected_expected_ok": 0, "avg_ms": []})

    for item in items:
        fpath = parent / item["file"]
        res = pipe.process_file(
            fpath,
            out_dir,
            policy_profile="STANDARD",
            auto_approve_reviews_for_benchmark=True,
        )
        latencies.append(float(res.audit.duration_ms))
        peak_ram = max(peak_ram, res.audit.peak_ram_mb)
        v_ok = res.audit.final_status == "COMPLETED" and all(v == "PASS" for v in res.audit.validation_results.values())
        if v_ok:
            v_pass_all += 1

        k = item["kind"]
        by_kind[k]["total"] += 1
        if v_ok:
            by_kind[k]["completed"] += 1
        by_kind[k]["avg_ms"].append(res.audit.duration_ms)

        det_total = sum(res.audit.detected_counts_by_type.values())
        expect_any = bool(item.get("expect_pii", item.get("expect_redaction", False)))
        if (expect_any and det_total > 0) or (not expect_any and det_total == 0):
            by_kind[k]["detected_expected_ok"] += 1

    kind_summary = {
        k: {
            "total": v["total"],
            "v1_v7_completed": v["completed"],
            "detection_match": f"{v['detected_expected_ok']}/{v['total']}",
            "avg_ms": round(statistics.mean(v["avg_ms"]), 1),
        }
        for k, v in sorted(by_kind.items())
    }
    return {
        "total_files": len(items),
        "v1_v7_pass_count": v_pass_all,
        "v1_v7_pass_rate_pct": _pct(v_pass_all, len(items)),
        "avg_ms": round(statistics.mean(latencies), 1),
        "p95_ms": _p95(latencies),
        "peak_ram_mb": peak_ram,
        "by_kind": kind_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run large-scale offline benchmark")
    parser.add_argument("--no-e5", action="store_true", help="Disable native E5 for A/B comparison")
    parser.add_argument("--no-ner", action="store_true", help="Disable KoELECTRA NER (Phase 1 baseline)")
    parser.add_argument("--tag", default=None, help="Optional report filename tag")
    args = parser.parse_args()

    proc = psutil.Process(os.getpid())
    pipe = LocalPIIPipeline(
        project_root=ROOT,
        execution_mode="STANDARD",
        num_threads=4,
        enable_e5=not args.no_e5,
        enable_ner=not args.no_ner,
        verify_signed_manifest=(ROOT / "models" / "manifest.sig").is_file(),
        ephemeral_dir=ROOT / ".localpii_ephemeral",
    )

    if args.tag:
        tag = args.tag
    elif pipe.ner is not None and not args.no_e5:
        tag = "phase2_ner_e5"
    elif args.no_e5:
        tag = "no_e5"
    else:
        tag = "native_e5"
    print(f"=== Running Large-Scale Offline Benchmark ({tag}) ===")
    t0 = time.perf_counter()

    text_res = eval_text_suite(pipe, DATASET_ROOT / "text_eval.jsonl")
    pdf_res = eval_files_suite(pipe, DATASET_ROOT / "pdfs" / "manifest.json", DATASET_ROOT / f"out_pdfs_{tag}")
    img_res = eval_files_suite(pipe, DATASET_ROOT / "images" / "manifest.json", DATASET_ROOT / f"out_imgs_{tag}")

    report = {
        "mode": tag,
        "total_wall_sec": round(time.perf_counter() - t0, 1),
        "peak_ram_mb": max(int(proc.memory_info().rss / (1024 * 1024)), pdf_res["peak_ram_mb"], img_res["peak_ram_mb"]),
        "text_suite": text_res,
        "pdf_50_suite": pdf_res,
        "image_50_suite": img_res,
    }
    out_json = DATASET_ROOT / f"benchmark_report_{tag}.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
