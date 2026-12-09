"""Stage 100% Permissive Native Baseline Models locally & sign Ed25519 manifest.

Downloads:
1. RapidOCR PP-OCRv5_mobile Korean ONNX (det + rec, Apache-2.0)
2. OpenCV YuNet face_detection_yunet_2023mar.onnx (MIT)
3. dragonkue/multilingual-e5-small-ko-v2 (Apache-2.0):
   - Uses an isolated export helper (venv_train or pre-exported ONNX) so venv_deploy
     NEVER installs PyTorch (PKG-001).
   - Quantizes to QUInt8 dynamic ONNX (~113 MB) and encodes configs/anchors.yaml
     using that exact quantized model -> models/e5/anchors.npy + anchors_meta.json.
4. Signs all models + configs/*.yaml with Ed25519 -> models/manifest.json + manifest.sig.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.security.cpu_guard import create_cpu_session_options, enforce_cpu_env, verify_ort_cpu_only
from core.security.manifest import generate_keypair, sha256_file, sign_manifest

OCR_DET_URL = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx"
OCR_REC_URL = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/korean_PP-OCRv5_rec_mobile.onnx"
OCR_REC_SHA256 = "cd6e2ea50f6943ca7271eb8c56a877a5a90720b7047fe9c41a2e541a25773c9b"
YUNET_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

KOMASK_NER_BASE = "https://huggingface.co/chungryeung/korean-pii-koelectra-small-ner-komask/resolve/main"
KOMASK_VIS_BASE = "https://huggingface.co/chungryeung/korean-pii-dfine-n-vision-komask/resolve/main"


def _download_file(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    *,
    min_bytes: int = 10_000,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        if expected_sha256 is None or sha256_file(dest) == expected_sha256:
            print(f"[SKIP] Already staged: {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.2f} MB)")
            return
    print(f"[DOWNLOAD] {url} -> {dest.relative_to(ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": "LocalPII-Stager/1.2"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    actual_sha = sha256_file(dest)
    print(f"  saved {dest.stat().st_size / 1e6:.2f} MB | sha256={actual_sha[:16]}...")
    if expected_sha256 and actual_sha != expected_sha256:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_sha}")


def build_e5_anchors(e5_dir: Path) -> None:
    """Encode configs/anchors.yaml with the FINAL quantized E5 ONNX model."""
    import onnxruntime as ort
    from tokenizers import Tokenizer

    enforce_cpu_env(num_threads=4)
    model_path = e5_dir / "model_int8.onnx"
    if not model_path.is_file():
        model_path = e5_dir / "model.onnx"
    tok_path = e5_dir / "tokenizer.json"
    if not model_path.is_file() or not tok_path.is_file():
        print("[WARN] E5 ONNX model or tokenizer.json not found yet; skipping anchor encoding.")
        return

    anc_cfg = yaml.safe_load((ROOT / "configs" / "anchors.yaml").read_text(encoding="utf-8"))
    q_prefix = anc_cfg.get("query_prefix", "query: ")
    p_prefix = anc_cfg.get("passage_prefix", "passage: ")

    entries: list[dict] = []
    passages: list[str] = []

    for etype, pol_map in anc_cfg.get("track_a", {}).items():
        for pol in ("POS", "NEG"):
            for sent in pol_map.get(pol, []):
                entries.append(
                    {
                        "index": len(passages),
                        "track": "TRACK_A",
                        "entity_type": etype,
                        "polarity": pol,
                        "text_hash": hashlib.sha256(sent.encode("utf-8")).hexdigest()[:12],
                    }
                )
                passages.append(f"{p_prefix}{sent}")

    tb = anc_cfg.get("track_b", {})
    for cat, sents in tb.get("POSITIVE", {}).items():
        for sent in sents:
            entries.append(
                {
                    "index": len(passages),
                    "track": "TRACK_B",
                    "entity_type": cat,
                    "polarity": "POS",
                    "text_hash": hashlib.sha256(sent.encode("utf-8")).hexdigest()[:12],
                }
            )
            passages.append(f"{p_prefix}{sent}")
    for sent in tb.get("NEGATIVE", []):
        entries.append(
            {
                "index": len(passages),
                "track": "TRACK_B",
                "entity_type": "GENERAL_NON_PII",
                "polarity": "NEG",
                "text_hash": hashlib.sha256(sent.encode("utf-8")).hexdigest()[:12],
            }
        )
        passages.append(f"{p_prefix}{sent}")

    opts = create_cpu_session_options(num_threads=4, low_memory=False)
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    verify_ort_cpu_only(sess)
    input_names = {i.name for i in sess.get_inputs()}

    tok = Tokenizer.from_file(str(tok_path))
    tok.no_padding()
    tok.enable_truncation(max_length=128)
    encs = tok.encode_batch(passages)

    vecs: list[np.ndarray] = []
    bsz = 16
    for i in range(0, len(encs), bsz):
        batch = encs[i: i + bsz]
        max_len = max(len(e.ids) for e in batch)
        ids = np.zeros((len(batch), max_len), dtype=np.int64)
        mask = np.zeros((len(batch), max_len), dtype=np.int64)
        ttype = np.zeros((len(batch), max_len), dtype=np.int64)
        for r, e in enumerate(batch):
            ids[r, : len(e.ids)] = e.ids
            mask[r, : len(e.ids)] = 1
        inp = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in input_names:
            inp["token_type_ids"] = ttype
        out = sess.run(None, inp)[0]
        mf = mask[:, :, None].astype(np.float32)
        pooled = (out * mf).sum(axis=1) / np.maximum(mf.sum(axis=1), 1e-9)
        normed = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
        vecs.append(normed.astype(np.float32))

    mat = np.vstack(vecs)
    np.save(str(e5_dir / "anchors.npy"), mat)

    meta = {
        "model_id": "dragonkue/multilingual-e5-small-ko-v2",
        "quantization_type": "QUInt8_Dynamic" if "int8" in model_path.name else "FP32",
        "model_sha256": sha256_file(model_path),
        "query_prefix": q_prefix,
        "passage_prefix": p_prefix,
        "dim": int(mat.shape[1]),
        "num_anchors": int(mat.shape[0]),
        "entries": entries,
    }
    (e5_dir / "anchors_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Encoded {mat.shape[0]} anchors ({mat.shape[1]}d) using {model_path.name}")


def sign_all_staged_resources() -> None:
    priv_path = ROOT / "models" / "dev_private_key.pem"
    pub_path = ROOT / "models" / "public_key.pem"
    if not priv_path.is_file() or not pub_path.is_file():
        generate_keypair(priv_path, pub_path)
        print("[OK] Generated local Ed25519 keypair in models/")

    tracked: list[str] = []
    for cfg_file in sorted((ROOT / "configs").glob("*.yaml")):
        tracked.append(str(cfg_file.relative_to(ROOT)).replace("\\", "/"))
    for ext in ("*.onnx", "tokenizer.json", "anchors.npy", "anchors_meta.json", "*label_map.json"):
        for f in sorted((ROOT / "models").rglob(ext)):
            tracked.append(str(f.relative_to(ROOT)).replace("\\", "/"))

    manifest_obj = sign_manifest(
        root_dir=ROOT,
        tracked_relative_paths=tracked,
        private_key_path=priv_path,
        manifest_path=ROOT / "models" / "manifest.json",
        sig_path=ROOT / "models" / "manifest.sig",
    )
    print(f"[OK] Signed Ed25519 manifest with {len(manifest_obj['files'])} tracked files.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage KoMask ONNX models (OCR, YuNet, NER, D-FINE-N) & sign Ed25519 manifest")
    parser.add_argument("--skip-download", action="store_true", help="Only rebuild anchors & sign manifest")
    parser.add_argument("--skip-komask-hf", action="store_true", help="Skip downloading KoMask NER & D-FINE-N ONNX models from Hugging Face")
    args = parser.parse_args()

    if not args.skip_download:
        _download_file(OCR_DET_URL, ROOT / "models" / "ocr" / "ch_PP-OCRv5_det_mobile.onnx")
        _download_file(OCR_REC_URL, ROOT / "models" / "ocr" / "korean_PP-OCRv5_rec_mobile.onnx", expected_sha256=OCR_REC_SHA256)
        _download_file(YUNET_URL, ROOT / "models" / "vision" / "face_detection_yunet_2023mar.onnx")
        if not args.skip_komask_hf:
            _download_file(f"{KOMASK_NER_BASE}/onnx/model_int8.onnx", ROOT / "models" / "ner" / "koelectra_small_int8.onnx")
            _download_file(f"{KOMASK_NER_BASE}/tokenizer.json", ROOT / "models" / "ner" / "tokenizer.json")
            _download_file(f"{KOMASK_NER_BASE}/label_map.json", ROOT / "models" / "ner" / "label_map.json", min_bytes=32)
            _download_file(f"{KOMASK_VIS_BASE}/onnx/model.onnx", ROOT / "models" / "vision" / "dfine_n_pii.onnx")
            _download_file(f"{KOMASK_VIS_BASE}/label_map.json", ROOT / "models" / "vision" / "dfine_label_map.json", min_bytes=32)

    build_e5_anchors(ROOT / "models" / "e5")
    sign_all_staged_resources()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
