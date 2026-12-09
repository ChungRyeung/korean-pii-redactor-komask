---
title: KoMask — Korean PII Detection & Masking Demo
emoji: 🛡️
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
license: apache-2.0
models:
  - chungryeung/korean-pii-koelectra-small-ner-komask
  - chungryeung/korean-pii-dfine-n-vision-komask
short_description: Browser-side Korean PII NER & Visual 4-Class Masking Demo
---

# 🛡️ KoMask — 100% Browser-Side Korean PII Detection & Redaction Demo

Live zero-server, 100% in-browser ONNX WebAssembly (`onnxruntime-web`) demo for the **[KoMask — Korean PII Detection Suite](https://huggingface.co/collections/chungryeung/komask-korean-pii-detection-suite)** by **[ChungRyeung](https://github.com/ChungRyeung/korean-pii-redactor-komask)**.

- **Privacy First**: All inference executes directly inside your browser via WebAssembly. Neither your text nor your images are ever uploaded to any server.
- **Text PII NER**: [`chungryeung/korean-pii-koelectra-small-ner-komask`](https://huggingface.co/chungryeung/korean-pii-koelectra-small-ner-komask) (19 Korean PII types / 39 BIO, 14.6 MB QInt8 ONNX)
- **Visual PII 4-Class**: [`chungryeung/korean-pii-dfine-n-vision-komask`](https://huggingface.co/chungryeung/korean-pii-dfine-n-vision-komask) (`STAMP`, `SIGNATURE`, `ID_CARD`, `LICENSE_PLATE`, 15.4 MB FP32 ONNX)
- **Full Python Engine (PDF/Image/OCR/CLI)**: [ChungRyeung/korean-pii-redactor-komask](https://github.com/ChungRyeung/korean-pii-redactor-komask)
- **License**: Apache License 2.0 (retain `LICENSE` & `NOTICE`, attribute `ChungRyeung (KoMask)` per Section 4(c)–(d)).
