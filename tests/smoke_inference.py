"""Smoke test: verify TensorRT EP and run SCRFD on one OAK frame.

Run: python3 tests/smoke_inference.py
Prints onnxruntime providers (must include TensorrtExecutionProvider for the
TensorRT path) and the face detections found in a single captured frame.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import onnxruntime as ort

from src.config import load_config
from src.camera.oak_source import OakCamera
from src.pipeline.face_detector import FaceDetector


def main():
    print("[smoke] onnxruntime", ort.__version__)
    print("[smoke] available providers:", ort.get_available_providers())
    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        print("[smoke][warn] TensorRT EP not available — will fall back to CUDA/CPU.")

    cfg = load_config()
    print("[smoke] loading SCRFD (first run builds the TRT engine; be patient)...")
    detector = FaceDetector(cfg)
    print("[smoke] detector active providers:", detector.model.active_providers)

    with OakCamera(cfg) as cam:
        for frame in cam.frames():
            faces = detector.detect(frame.color)
            print(f"[smoke] detected {len(faces)} face(s)")
            for i, f in enumerate(faces):
                bb = [round(float(v), 1) for v in f.bbox]
                print(f"   face {i}: score={f.score:.2f} bbox={bb}")
            break  # single frame is enough


if __name__ == "__main__":
    main()
