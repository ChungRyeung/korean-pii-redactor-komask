"""Safe Hugging Face Hub Publisher for LocalPII Fine-Tuned Models.

Performs pre-flight security & integrity checks (no private .pem keys, no offline flags,
valid Model Card YAML frontmatter, exact repository structure) before uploading to HF Hub.

Usage:
  1. Login once:
     .\\venv_train\\Scripts\\hf.exe auth login
     (or set environment variable HF_TOKEN=hf_...)
  2. Dry-run verification:
     .\\venv_train\\Scripts\\python.exe scripts\\publish_to_hf.py --namespace <your_hf_id> --dry-run
  3. Publish both repositories:
     .\\venv_train\\Scripts\\python.exe scripts\\publish_to_hf.py --namespace <your_hf_id>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_hf_release import build_ner_package, build_vision_package

FORBIDDEN_EXTS = {".pem", ".key", ".sig", ".env", ".pfx"}
FORBIDDEN_SUBSTRINGS = ("C:\\Users\\", "/Users/", "dev_private_key")


def preflight_validate_repo(repo_dir: Path, expected_files: list[str]) -> list[str]:
    errors: list[str] = []
    if not repo_dir.is_dir():
        return [f"Missing release directory: {repo_dir}"]

    for req in expected_files:
        if not (repo_dir / req).is_file():
            errors.append(f"Missing required file: {req}")

    for p in repo_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in FORBIDDEN_EXTS:
            errors.append(f"Forbidden secret/key file in release dir: {p.name}")
        if p.suffix.lower() in (".json", ".md", ".py", ".txt"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for bad in FORBIDDEN_SUBSTRINGS:
                if bad in txt:
                    errors.append(f"Local machine path/secret leak ({bad}) detected in {p.name}")

    # Validate README.md YAML frontmatter
    readme = (repo_dir / "README.md").read_text(encoding="utf-8")
    if not readme.startswith("---\n"):
        errors.append("README.md missing YAML frontmatter header")
    else:
        parts = readme.split("---\n", 2)
        if len(parts) < 3:
            errors.append("README.md YAML frontmatter not closed")
        else:
            try:
                meta = yaml.safe_load(parts[1])
                if meta.get("license") != "apache-2.0":
                    errors.append(f"Expected license 'apache-2.0', got {meta.get('license')}")
                if not meta.get("pipeline_tag"):
                    errors.append("Missing pipeline_tag in README.md YAML")
            except Exception as exc:
                errors.append(f"Invalid README.md YAML: {exc}")

    # Verify tokenizer_config.json has no offline flags
    tc = repo_dir / "tokenizer_config.json"
    if tc.is_file():
        cfg = json.loads(tc.read_text(encoding="utf-8"))
        if cfg.get("is_local") or cfg.get("local_files_only"):
            errors.append("tokenizer_config.json still contains offline is_local/local_files_only flag")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate & publish LocalPII models to Hugging Face Hub")
    parser.add_argument("--namespace", default=None, help="HF username or organization (auto-detected if logged in)")
    parser.add_argument("--only", choices=["all", "ner", "vision"], default="all")
    parser.add_argument("--private", action="store_true", help="Create private repositories instead of public")
    parser.add_argument("--dry-run", action="store_true", help="Build & validate packages without uploading")
    parser.add_argument("--commit-message", default="Initial Apache-2.0 release (Safetensors + Pure-CPU ONNX)")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    namespace = args.namespace
    if not namespace:
        if args.dry_run:
            namespace = "<YOUR_HF_USERNAME>"
        else:
            who = api.whoami()
            namespace = who["name"]
            print(f"[AUTH] Logged in as Hugging Face user: {namespace}")

    out_root = ROOT / "release" / "huggingface"
    targets: list[tuple[str, Path, list[str]]] = []

    if args.only in ("all", "ner"):
        ner_dir = out_root / "korean-pii-koelectra-small-ner-komask"
        build_ner_package(ner_dir, namespace)
        targets.append((
            f"{namespace}/korean-pii-koelectra-small-ner-komask",
            ner_dir,
            ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "label_map.json", "onnx/model_int8.onnx", "inference_onnx.py", "README.md", "LICENSE", "NOTICE"],
        ))

    if args.only in ("all", "vision"):
        vis_dir = out_root / "korean-pii-dfine-n-vision-komask"
        build_vision_package(vis_dir, namespace)
        targets.append((
            f"{namespace}/korean-pii-dfine-n-vision-komask",
            vis_dir,
            ["model.safetensors", "config.json", "preprocessor_config.json", "label_map.json", "onnx/model.onnx", "inference_onnx.py", "README.md", "LICENSE", "NOTICE"],
        ))

    for repo_id, repo_dir, req_files in targets:
        errs = preflight_validate_repo(repo_dir, req_files)
        if errs:
            print(f"[FAIL] Preflight failed for {repo_id}:")
            for e in errs:
                print(f"  - {e}")
            return 1
        total_mb = sum(p.stat().st_size for p in repo_dir.rglob("*") if p.is_file()) / 1e6
        print(f"[PASS] Preflight OK: {repo_id} ({total_mb:.2f} MB) -> {repo_dir}")

    if args.dry_run:
        print("\n[DRY-RUN] All packages validated cleanly. Re-run without --dry-run to publish to Hugging Face Hub.")
        return 0

    if "<YOUR_HF_USERNAME>" in namespace:
        print("[ERROR] Pass --namespace <your_hf_id> or authenticate via `hf auth login` first.")
        return 1

    for repo_id, repo_dir, _ in targets:
        print(f"\n[UPLOAD] Creating/updating https://huggingface.co/{repo_id} (private={args.private})...")
        api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)
        url = api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(repo_dir),
            commit_message=args.commit_message,
        )
        print(f"[PUBLISHED] {url}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
