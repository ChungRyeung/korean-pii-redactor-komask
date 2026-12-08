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

1. **Stage base native models (RapidOCR + YuNet + E5 anchors + Ed25519 manifest)**:
   ```bash
   python scripts/export_e5_onnx.py         # Run in venv_train
   python scripts/stage_models.py           # Run in venv_deploy
   ```
2. **Stage fine-tuned NER & D-FINE-N models**:
   - Either train locally using `training/ner/` and `training/vision_dfine/`, or download the pre-exported ONNX files from Hugging Face Hub:
     - NER: `https://huggingface.co/chungryeung/korean-pii-koelectra-small-ner-komask` → `onnx/model_int8.onnx`, `tokenizer.json`, `label_map.json` into `models/ner/` (`koelectra_small_int8.onnx`)
     - Visual 4-Class: `https://huggingface.co/chungryeung/korean-pii-dfine-n-vision-komask` → `onnx/model.onnx`, `label_map.json` into `models/vision/` (`dfine_n_pii.onnx`, `dfine_label_map.json`)
3. **Re-sign Ed25519 manifest**:
   ```bash
   python scripts/stage_models.py --skip-download
   ```
