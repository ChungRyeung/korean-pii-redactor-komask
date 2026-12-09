# Staged Local Models Directory

Large binary model weights (`*.onnx`, `*.npy`, `tokenizer.json`) and local signing keys (`*.pem`, `manifest.sig`) are intentionally excluded from Git.

## Expected Layout

```text
models/
├── ocr/
│   ├── ch_PP-OCRv5_det_mobile.onnx         # RapidOCR PP-OCRv5_mobile det (Apache-2.0)
│   └── korean_PP-OCRv5_rec_mobile.onnx     # RapidOCR PP-OCRv5_mobile Korean rec (Apache-2.0)
├── vision/
│   ├── face_detection_yunet_2023mar.onnx   # OpenCV YuNet face detector (MIT)
│   ├── dfine_n_pii.onnx                    # KoMask D-FINE-N 4-class visual PII (korean-pii-dfine-n-vision-komask, Apache-2.0)
│   └── dfine_label_map.json
├── ner/
│   ├── koelectra_small_int8.onnx           # KoMask KoELECTRA-small QInt8 NER (korean-pii-koelectra-small-ner-komask, Apache-2.0)
│   ├── tokenizer.json
│   └── label_map.json
└── e5/
    ├── model_int8.onnx                     # multilingual-e5-small-ko-v2 QUInt8 (Apache-2.0)
    ├── tokenizer.json
    ├── anchors.npy
    └── anchors_meta.json
```

## How to Populate

1. **One-step staging (RapidOCR + YuNet + KoMask NER + KoMask D-FINE-N + Ed25519 manifest)**:
   ```bash
   python scripts/stage_models.py           # Downloads OCR, YuNet, and KoMask NER/D-FINE-N from Hugging Face
   ```
2. **Optional E5 context / Track-B semantic verifier (`models/e5/`)**:
   ```bash
   python scripts/export_e5_onnx.py         # Run in venv_train (optional)
   python scripts/stage_models.py --skip-download
   ```
   *(If any enabled model is missing, `LocalPIIPipeline` and `apps.cli.main` now emit an explicit warning instead of falling back silently. Pass `--require-models` to fail fast when a model is absent.)*
