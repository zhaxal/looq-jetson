"""Thin onnxruntime wrapper that runs ONNX models accelerated by TensorRT.

We use onnxruntime's TensorrtExecutionProvider so ONNX graphs are compiled to
TensorRT engines (cached on disk) without hand-writing TensorRT/pycuda bindings.
CUDA and CPU providers are registered as fallbacks for unsupported ops.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class TRTModel:
    """Loads one ONNX model and runs inference via the configured providers."""

    def __init__(self, model_path: str, inference_cfg, provider_overrides: Optional[List[str]] = None):
        if ort is None:
            raise RuntimeError("onnxruntime is not installed; run install/setup_jetson.sh")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"model not found: {model_path}\nRun install/download_models.sh")

        self.model_path = model_path
        requested = provider_overrides or inference_cfg.providers
        available = set(ort.get_available_providers())

        cache_dir = inference_cfg.trt_engine_cache_dir
        os.makedirs(cache_dir, exist_ok=True)

        providers = []
        for name in requested:
            if name not in available:
                continue
            if name == "TensorrtExecutionProvider":
                providers.append((name, {
                    "trt_fp16_enable": bool(inference_cfg.trt_fp16),
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": cache_dir,
                    "trt_timing_cache_enable": True,
                }))
            elif name == "CUDAExecutionProvider":
                providers.append((name, {}))
            else:
                providers.append(name)
        if not providers:
            providers = ["CPUExecutionProvider"]

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options=so, providers=providers)
        self.active_providers = self.session.get_providers()

        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape  # may contain dynamic dims
        self.output_names = [o.name for o in self.session.get_outputs()]

    def run(self, feeds: Dict[str, np.ndarray]) -> List[np.ndarray]:
        return self.session.run(self.output_names, feeds)

    def infer(self, blob: np.ndarray) -> List[np.ndarray]:
        """Convenience for single-input models."""
        return self.run({self.input_name: blob})
