"""SEC-002: Strict CPU-Only Enforcement for AI, OCR, and CV execution paths.

Never uses `assert` (which can be stripped by `python -O`); raises explicit
RuntimeError on any GPU provider or OpenCL violation.
"""

from __future__ import annotations

import os
import sys
from typing import Any


def enforce_cpu_env(num_threads: int = 4) -> None:
    """Must be invoked BEFORE importing onnxruntime, cv2, or numpy."""
    threads = str(max(1, int(num_threads)))
    if sys.platform == "win32":
        os.environ["CUDA_VISIBLE_DEVICES"] = ","
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    os.environ["OMP_NUM_THREADS"] = threads
    os.environ["OPENBLAS_NUM_THREADS"] = threads
    os.environ["MKL_NUM_THREADS"] = threads
    os.environ["NUMEXPR_NUM_THREADS"] = threads
    os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def create_cpu_session_options(num_threads: int = 4, low_memory: bool = False) -> Any:
    """Create strict CPU-only ONNX Runtime SessionOptions."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = not low_memory
    return opts


def verify_ort_cpu_only(session: Any) -> None:
    """Explicitly reject any non-CPUExecutionProvider (SEC-002)."""
    providers = list(session.get_providers())
    if providers != ["CPUExecutionProvider"]:
        raise RuntimeError(
            f"SEC-002 violation: ONNX Runtime session loaded non-CPU providers: {providers}"
        )


def verify_cv2_cpu_only(num_threads: int = 2) -> None:
    """Disable OpenCV OpenCL/GPU path and bound thread count to avoid oversubscription."""
    import cv2

    cv2.ocl.setUseOpenCL(False)
    if cv2.ocl.useOpenCL():
        raise RuntimeError("SEC-002 violation: OpenCV OpenCL could not be disabled")
    cv2.setNumThreads(max(1, int(num_threads)))


def verify_no_gpu_packages_loaded() -> None:
    """Ensure PyTorch / GPU ORT modules are not loaded in deploy runtime (PKG-001)."""
    forbidden = ("torch", "cuda", "onnxruntime_gpu", "onnxruntime_directml")
    loaded = [name for name in sys.modules if any(name == f or name.startswith(f"{f}.") for f in forbidden)]
    if loaded:
        raise RuntimeError(f"PKG-001 violation: Forbidden GPU/PyTorch modules loaded: {loaded}")
