"""LocalPII v1.2 CLI Runner (Single file or directory batch, zero-PII audit output)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.orchestrator.pipeline import LocalPIIPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="LocalPII v1.2 CPU-Only Offline PII Masking CLI")
    parser.add_argument("input", type=Path, help="Input file or directory (PDF/JPG/PNG/TIFF)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--profile", choices=["STANDARD", "STRICT"], default="STANDARD")
    parser.add_argument("--mode", choices=["STANDARD", "LOW_MEMORY"], default="STANDARD")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--audit-out", type=Path, default=None, help="Path to write zero-PII audit_report.json")
    parser.add_argument("--auto-redact-reviews", action="store_true", help="Auto-approve REVIEW items as REDACT (benchmark/CLI batch)")
    parser.add_argument("--verify-manifest", action="store_true", help="Require Ed25519 signed manifest check")
    parser.add_argument("--require-models", action="store_true", help="Fail fast if any enabled ONNX model (NER/D-FINE/OCR/YuNet/E5) is missing")
    args = parser.parse_args()

    pipe = LocalPIIPipeline(
        project_root=ROOT,
        execution_mode=args.mode,
        num_threads=args.threads,
        verify_signed_manifest=args.verify_manifest,
        require_enabled_models=args.require_models,
    )
    if pipe.missing_models:
        print(
            "[WARN] Some enabled models are missing and running in degraded/fallback mode:\n"
            + "\n".join(f"  - {item}" for item in pipe.missing_models)
            + "\n  Run `python scripts/stage_models.py` to download OCR/YuNet/KoMask NER/D-FINE-N models.",
            file=sys.stderr,
        )

    inputs = [args.input] if args.input.is_file() else sorted(
        p for p in args.input.rglob("*") if p.is_file() and p.suffix.lower() in {".pdf", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    )
    args.output.mkdir(parents=True, exist_ok=True)

    audits = []
    for p in inputs:
        res = pipe.process_file(
            p,
            args.output,
            policy_profile=args.profile,
            auto_approve_reviews_for_benchmark=args.auto_redact_reviews,
        )
        audits.append(res.audit.model_dump())
        print(
            f"[{res.audit.final_status}] {res.audit.file_id} "
            f"detected={res.audit.detected_counts_by_type} "
            f"V={res.audit.validation_results} "
            f"{res.audit.duration_ms}ms peak={res.audit.peak_ram_mb}MB"
        )

    if args.audit_out:
        args.audit_out.parent.mkdir(parents=True, exist_ok=True)
        args.audit_out.write_text(json.dumps(audits, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
