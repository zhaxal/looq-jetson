"""Age / gender / emotion estimation for a detected face.

- Age & gender: InsightFace `genderage` ONNX (aligned 96x96 BGR crop).
- Emotion:      ONNX Model Zoo `emotion-ferplus-8` (64x64 grayscale crop).

Both run through the TensorRT execution provider. Crops are built in-memory and
never persisted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.inference.trt_runner import TRTModel
from src.inference.onnx_static import ensure_static_input

EMOTION_LABELS = ["neutral", "happiness", "surprise", "sadness",
                  "anger", "disgust", "fear", "contempt"]


@dataclass
class Attributes:
    age: Optional[float] = None      # estimated years
    gender: Optional[str] = None     # "M" | "F"
    emotion: Optional[str] = None    # dominant emotion label


def _center_crop_affine(img: np.ndarray, bbox: np.ndarray, out_size: int) -> np.ndarray:
    """Scale+translate the bbox region into an out_size square (rotation-free)."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    scale = out_size / (max(w, h) * 1.5)
    M = np.array([[scale, 0, -cx * scale + out_size / 2.0],
                  [0, scale, -cy * scale + out_size / 2.0]], dtype=np.float32)
    return cv2.warpAffine(img, M, (out_size, out_size), borderValue=0)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


class AttributeEstimator:
    def __init__(self, cfg):
        self.cfg = cfg.attributes
        self._genderage = None
        self._emotion = None

        if self.cfg.enable_age or self.cfg.enable_gender:
            # Freeze the dynamic batch dim so the TensorRT EP can build an engine.
            ga = ensure_static_input(
                self.cfg.genderage_model, (1, 3, 96, 96), cfg.inference.trt_engine_cache_dir)
            self._genderage = TRTModel(ga, cfg.inference)
        if self.cfg.enable_emotion:
            # emotion-ferplus input is already static [1,1,64,64].
            self._emotion = TRTModel(self.cfg.emotion_model, cfg.inference)

    def predict(self, img: np.ndarray, bbox: np.ndarray) -> Attributes:
        result = Attributes()

        if self._genderage is not None:
            crop = _center_crop_affine(img, bbox, 96)
            blob = cv2.dnn.blobFromImage(crop, 1.0, (96, 96), (0, 0, 0), swapRB=True)
            pred = self._genderage.infer(blob.astype(np.float32))[0].flatten()
            if self.cfg.enable_gender:
                result.gender = "M" if int(np.argmax(pred[:2])) == 1 else "F"
            if self.cfg.enable_age:
                result.age = float(pred[2] * 100.0)

        if self._emotion is not None:
            crop = _center_crop_affine(img, bbox, 64)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
            blob = gray.reshape(1, 1, 64, 64)
            scores = self._emotion.infer(blob)[0].flatten()
            result.emotion = EMOTION_LABELS[int(np.argmax(_softmax(scores)))]

        return result
