"""Video-file frame source — drop-in replacement for OakCamera during offline testing.

Resizes frames to the configured preview dimensions and throttles to the configured
fps so the rest of the pipeline sees the same frame shape it expects from live capture.
No depth or calibrated intrinsics are available; head-pose falls back to approx_intrinsics.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from src.camera.oak_source import Frame, approx_intrinsics


class VideoFileSource:
    """Context manager that yields Frame objects from a video file."""

    def __init__(self, path: str, cfg):
        self.path = path
        self.cfg = cfg
        self._cap: cv2.VideoCapture | None = None

    def __enter__(self) -> "VideoFileSource":
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video file: {self.path}")
        src_fps = self._cap.get(cv2.CAP_PROP_FPS) or self.cfg.camera.fps
        self._frame_step = max(1, round(src_fps / self.cfg.camera.fps))
        self._src_fps = src_fps
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(
            f"[video] {w}x{h} @ {src_fps:.1f}fps  "
            f"({total} frames)  "
            f"→ reading every {self._frame_step} frame(s) "
            f"(target {self.cfg.camera.fps}fps)"
        )
        return self

    def __exit__(self, *exc) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def frames(self):
        """Generator yielding resized Frame objects at the configured fps."""
        tw = self.cfg.camera.preview_width
        th = self.cfg.camera.preview_height
        intrinsics = approx_intrinsics(tw, th)
        target_dt = 1.0 / self.cfg.camera.fps
        cap = self._cap
        step = self._frame_step
        frame_idx = 0

        while True:
            t0 = time.monotonic()
            ret, bgr = cap.read()
            if not ret:
                break
            frame_idx += 1

            # Skip frames to match target fps
            if frame_idx % step != 0:
                continue

            color = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_LINEAR)
            yield Frame(color=color, depth=None, intrinsics=intrinsics)

            # Pace output so the display/FPS counter looks realistic
            elapsed = time.monotonic() - t0
            wait = target_dt - elapsed
            if wait > 0:
                time.sleep(wait)
