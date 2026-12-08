"""Export dragonkue/multilingual-e5-small-ko-v2 to ONNX + QUInt8 Dynamic Quantization.

Intended to run ONLY inside isolated venv_train (with PyTorch + transformers + onnx),
keeping venv_deploy 100% free of PyTorch/CUDA (PKG-001).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "dragonkue/multilingual-e5-small-ko-v2"


def main() -> int:
    out_dir = ROOT / "models" / "e5"
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "model_fp32_tmp.onnx"
    int8_path = out_dir / "model_int8.onnx"
    tok_path = out_dir / "tokenizer.json"

    if int8_path.is_file() and tok_path.is_file():
        print(f"[SKIP] Already exported: {int8_path} ({int8_path.stat().st_size / 1e6:.1f} MB)")
        return 0

    print(f"[EXPORT] Loading {MODEL_ID} on CPU (eager attention) for ONNX export...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, attn_implementation="eager")
    model.eval()

    # Save fast Rust tokenizer.json for PyTorch-free runtime
    tmp_tok_dir = out_dir / "_tok_tmp"
    tokenizer.save_pretrained(str(tmp_tok_dir))
    shutil.copy2(tmp_tok_dir / "tokenizer.json", tok_path)
    shutil.rmtree(tmp_tok_dir, ignore_errors=True)

    dummy = tokenizer(
        ["query: 입금 계좌번호 확인", "query: 패딩 마스크 추적을 위한 더 긴 두 번째 문장 예시입니다."],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    )

    input_names = ["input_ids", "attention_mask"]
    inputs = (dummy["input_ids"], dummy["attention_mask"])
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
    }
    if "token_type_ids" in dummy:
        input_names.append("token_type_ids")
        inputs = (*inputs, dummy["token_type_ids"])
        dynamic_axes["token_type_ids"] = {0: "batch_size", 1: "sequence_length"}

    class _Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            if token_type_ids is not None:
                return self.m(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
            return self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    print(f"[EXPORT] Exporting FP32 ONNX -> {fp32_path.name} ...")
    with torch.no_grad():
        torch.onnx.export(
            _Wrapper(model),
            inputs,
            str(fp32_path),
            input_names=input_names,
            output_names=["last_hidden_state"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    print(f"[QUANT] Applying QUInt8 Dynamic Quantization -> {int8_path.name} ...")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )
    fp32_path.unlink(missing_ok=True)
    # Remove any external data sidecar if created
    for sidecar in out_dir.glob("model_fp32_tmp.onnx*"):
        sidecar.unlink(missing_ok=True)

    print(f"[OK] Exported {int8_path.name}: {int8_path.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
