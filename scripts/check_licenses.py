"""PKG-001 & PKG-003 Automated License & Dependency Hard-Gate Checker.

Runs `pip-licenses --format=json` inside venv_deploy and fails immediately if:
1. Any forbidden GPU/PyTorch package is installed (PKG-001), or
2. Any AGPL / non-exception GPL / CC BY-SA / NC / unknown non-permissive license
   is detected in direct or transitive dependencies (PKG-003).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

FORBIDDEN_PACKAGES = {
    "torch",
    "torchvision",
    "torchaudio",
    "onnxruntime-gpu",
    "onnxruntime-directml",
    "pymupdf",
    "fitz",
    "ultralytics",
    "tkinterdnd2",
}

FORBIDDEN_LICENSE_TOKENS = (
    "agpl",
    "gpl-3",
    "gplv3",
    "gpl-2",
    "gplv2",
    "lgpl",
    "cc-by-sa",
    "cc by-sa",
    "cc-by-nc",
    "cc by-nc",
    "non-commercial",
    "noncommercial",
    "sharealike",
)

# Dev/test-only packages excluded when checking strict deploy bundle
DEV_ONLY_PACKAGES = {
    "pytest",
    "pluggy",
    "iniconfig",
    "pip-licenses",
    "prettytable",
    "wcwidth",
    "reportlab",
    "pip",
    "setuptools",
    "wheel",
}

# Verified permissive exceptions where PyPI metadata strings are non-standard
VERIFIED_PERMISSIVE_OVERRIDES = {
    "pillow": "MIT-CMU",
    "pil": "MIT-CMU",
    "pypdfium2": "Apache-2.0 OR BSD-3-Clause",
    "pikepdf": "MPL-2.0",
    "pyclipper": "MIT",
    "zxing-cpp": "Apache-2.0",
    "opencv-python-headless": "Apache-2.0",
    "certifi": "MPL-2.0",
    "idna": "BSD-3-Clause",
    "urllib3": "MIT",
    "charset-normalizer": "MIT",
    "requests": "Apache-2.0",
    "packaging": "Apache-2.0 OR BSD-2-Clause",
    "cryptography": "Apache-2.0 OR BSD-3-Clause",
    "cffi": "MIT",
    "pycparser": "BSD-3-Clause",
    "lxml": "BSD-3-Clause",
    "pyyaml": "MIT",
    "rapidocr": "Apache-2.0",
    "shapely": "BSD-3-Clause",
    "omegaconf": "BSD-3-Clause",
    "onnxruntime": "MIT",
    "tokenizers": "Apache-2.0",
    "huggingface-hub": "Apache-2.0",
    "hf-xet": "Apache-2.0",
    "pydantic": "MIT",
    "pydantic-core": "MIT",
    "numpy": "BSD-3-Clause",
    "protobuf": "3-Clause BSD License",
    "flatbuffers": "Apache-2.0",
    "psutil": "BSD-3-Clause",
    "colorlog": "MIT",
    "colorama": "BSD-3-Clause",
    "tqdm": "MPL-2.0 AND MIT",
    "six": "MIT",
    "typing-extensions": "PSF-2.0",
    "typing-inspection": "MIT",
    "annotated-types": "MIT",
    "filelock": "Unlicense",
    "fsspec": "BSD-3-Clause",
    "anyio": "MIT",
    "click": "BSD-3-Clause",
    "h11": "MIT",
    "httpcore2": "BSD-3-Clause",
    "httpx2": "BSD-3-Clause",
    "truststore": "MIT",
    "pygments": "BSD-2-Clause",
}


def run_license_audit(python_exe: str | None = None, include_dev: bool = False) -> tuple[bool, list[dict], list[str]]:
    exe = python_exe or sys.executable
    cmd = [exe, "-m", "piplicenses", "--format=json", "--with-urls", "--with-authors"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    pkgs: list[dict] = json.loads(proc.stdout)

    violations: list[str] = []
    audited: list[dict] = []

    for pkg in pkgs:
        name = pkg.get("Name", "")
        lname = name.lower().replace("_", "-")
        lic = pkg.get("License", "UNKNOWN")
        if not include_dev and lname in DEV_ONLY_PACKAGES:
            continue

        audited.append(pkg)

        if lname in FORBIDDEN_PACKAGES:
            violations.append(f"PKG-001/003 FORBIDDEN PACKAGE: {name} ({lic})")
            continue

        lic_lower = lic.lower()
        # Allow PyInstaller GPL-2.0-with-bootloader-exception only
        if lname == "pyinstaller" and "bootloader" in lic_lower:
            continue

        if any(tok in lic_lower for tok in FORBIDDEN_LICENSE_TOKENS):
            violations.append(f"PKG-003 FORBIDDEN LICENSE: {name} -> {lic}")
        elif lic_lower in ("unknown", "") and lname not in VERIFIED_PERMISSIVE_OVERRIDES:
            violations.append(f"PKG-003 UNVERIFIED LICENSE: {name} -> {lic}")

    return len(violations) == 0, audited, violations


def main() -> int:
    ok, audited, violations = run_license_audit()
    print(f"[License Gate] Audited {len(audited)} deploy packages.")
    for pkg in sorted(audited, key=lambda x: x["Name"].lower()):
        print(f"  - {pkg['Name']}=={pkg['Version']} : {pkg['License']}")

    out_dir = Path("packaging")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sbom_licenses.json").write_text(
        json.dumps(audited, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not ok:
        print("\n[FAIL] License / Dependency Gate Violations:")
        for v in violations:
            print(f"  ! {v}")
        return 1

    print("\n[PASS] PKG-001 (PyTorch/CUDA=0) & PKG-003 (License Contamination=0) PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
