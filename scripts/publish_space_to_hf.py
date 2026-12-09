"""Publish KoMask 100% Free Static Space Demo (In-Browser ONNX WebAssembly).

Uploads space/ to https://huggingface.co/spaces/<namespace>/<space-name>
using Hugging Face Static Spaces (free for all accounts — no PRO required)
and automatically attaches it to the KoMask Collection.

Usage:
  1. Dry-run preflight validation:
     .\\venv_train\\Scripts\\python.exe scripts\\publish_space_to_hf.py --dry-run
  2. Publish to Hugging Face Static Spaces (100% free):
     .\\venv_train\\Scripts\\python.exe scripts\\publish_space_to_hf.py --namespace chungryeung
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SPACE_DIR = ROOT / "space"

REQUIRED_FILES = (
    "index.html",
    "styles.css",
    "komask_core.js",
    "app.js",
    "README.md",
    "LICENSE",
    "NOTICE",
)
FORBIDDEN_EXTS = {".pem", ".key", ".sig", ".env", ".onnx", ".safetensors"}


def validate_space(space_dir: Path) -> list[str]:
    errs: list[str] = []
    for req in REQUIRED_FILES:
        if not (space_dir / req).is_file():
            errs.append(f"Missing required Static Space file: {req}")

    readme = space_dir / "README.md"
    if readme.is_file():
        txt = readme.read_text(encoding="utf-8")
        parts = txt.split("---\n", 2)
        if not txt.startswith("---\n") or len(parts) < 3:
            errs.append("space/README.md missing valid YAML frontmatter")
        else:
            meta = yaml.safe_load(parts[1])
            if meta.get("sdk") != "static":
                errs.append(f"Expected sdk='static' (free tier), got {meta.get('sdk')}")
            short_desc = str(meta.get("short_description", ""))
            if len(short_desc) > 60:
                errs.append(f"short_description exceeds HF 60-char limit ({len(short_desc)} chars)")
            title = str(meta.get("title", ""))
            if len(title) > 64:
                errs.append(f"title exceeds HF 64-char limit ({len(title)} chars)")

    examples_dir = space_dir / "examples"
    sample_jpgs = list(examples_dir.glob("*.jpg")) if examples_dir.is_dir() else []
    if len(sample_jpgs) < 4:
        errs.append(f"Expected 4 synthetic visual example images in space/examples/, found {len(sample_jpgs)}")

    for p in space_dir.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix.lower() == ".pyc":
            continue
        if p.suffix.lower() in FORBIDDEN_EXTS:
            errs.append(f"Forbidden secret or heavy binary in Space dir: {p.name}")
        if p.stat().st_size > 2 * 1024 * 1024:
            errs.append(f"File too large for lightweight Space (>2MB): {p.name}")
    return errs


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish KoMask Static Space to Hugging Face (Free)")
    parser.add_argument("--namespace", default="chungryeung", help="HF username or org")
    parser.add_argument("--space-name", default="komask-demo", help="HF Space slug")
    parser.add_argument(
        "--collection-slug",
        default="chungryeung/komask-korean-pii-detection-suite",
        help="Optional collection slug prefix to attach Space",
    )
    parser.add_argument("--private", action="store_true", help="Create private Space instead of public")
    parser.add_argument("--dry-run", action="store_true", help="Validate space/ locally without uploading")
    args = parser.parse_args()

    errs = validate_space(SPACE_DIR)
    if errs:
        print("[FAIL] Static Space preflight failed:")
        for e in errs:
            print(f"  - {e}")
        return 1

    total_kb = sum(
        p.stat().st_size
        for p in SPACE_DIR.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() != ".pyc"
    ) / 1024.0
    repo_id = f"{args.namespace}/{args.space_name}"
    print(f"[PASS] Static Space preflight OK: {repo_id} ({total_kb:.1f} KB) -> {SPACE_DIR}")

    if args.dry_run:
        print("[DRY-RUN] Static Space validated cleanly. Re-run without --dry-run to deploy for FREE.")
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    print(f"[UPLOAD] Creating/updating FREE Static Space https://huggingface.co/spaces/{repo_id} ...")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="static",
        private=args.private,
        exist_ok=True,
    )
    url = api.upload_folder(
        repo_id=repo_id,
        repo_type="space",
        folder_path=str(SPACE_DIR),
        ignore_patterns=["__pycache__", "__pycache__/*", "*.pyc"],
        delete_patterns=["app.py", "requirements.txt"],
        commit_message="Deploy KoMask 100% browser-side ONNX WebAssembly Static Space demo",
    )
    print(f"[PUBLISHED] Free Static Space URL: https://huggingface.co/spaces/{repo_id}")
    print(f"  Commit: {url}")

    try:
        cols = api.list_collections(owner=args.namespace)
        target_col = next((c for c in cols if c.slug.startswith(args.collection_slug)), None)
        if target_col is not None:
            api.add_collection_item(
                target_col.slug,
                repo_id,
                "space",
                note="Live 100% In-Browser ONNX Web Demo (Zero Server Upload, Text NER + Visual 4-Class)",
                exists_ok=True,
            )
            print(f"[COLLECTION] Added Space to {target_col.url}")
    except Exception as exc:
        print(f"[WARN] Could not auto-attach Space to collection: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
