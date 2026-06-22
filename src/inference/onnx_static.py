"""Freeze a dynamic-shape ONNX input to a static shape.

The onnxruntime TensorRT execution provider cannot build an engine for a model
with dynamic input dims (e.g. SCRFD's `[1,3,?,?]`, or a `None` batch dim) unless
given an explicit optimization profile. Rewriting the input to a fixed shape lets
TRT build directly, removes ORT's output-shape-mismatch warnings, and avoids
per-shape engine rebuilds at runtime. The rewritten model is cached on disk.
"""
from __future__ import annotations

import os

import onnx


def _is_dynamic(dims) -> bool:
    return any(d.HasField("dim_param") or d.dim_value == 0 for d in dims)


def ensure_static_input(model_path: str, target_shape, cache_dir: str) -> str:
    """Return a path to a model whose first input is fixed to `target_shape`.

    If the model's input is already fully static, the original path is returned
    unchanged. `target_shape` must include every dim (e.g. (1, 3, 352, 640)).
    """
    model = onnx.load(model_path)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    if not _is_dynamic(dims):
        return model_path

    os.makedirs(cache_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(model_path))[0]
    shape_tag = "x".join(str(s) for s in target_shape)
    out_path = os.path.join(cache_dir, f"{base}_static_{shape_tag}.onnx")
    if os.path.exists(out_path):
        return out_path

    if len(dims) != len(target_shape):
        raise ValueError(
            f"target_shape {target_shape} rank != model input rank {len(dims)}")
    for d, value in zip(dims, target_shape):
        d.dim_value = int(value)  # setting dim_value clears any dim_param (oneof)

    # Drop declared output shapes (baked for a different input size) so the
    # runtime computes them fresh and ORT does not warn about a mismatch.
    for out in model.graph.output:
        del out.type.tensor_type.shape.dim[:]

    onnx.save(model, out_path)
    return out_path
