"""Live preview overlays (development only). Draws on a copy; persists nothing."""
from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from src.analytics.events import TrackState, age_to_bucket

_GREEN = (0, 200, 0)
_RED = (0, 0, 230)
_WHITE = (255, 255, 255)


def _label_lines(state: TrackState, cfg) -> List[str]:
    lines = [f"id {state.track_id}  {state.looking_seconds:.1f}s look"]
    attrs = state.last_attrs
    if attrs is not None:
        bits = []
        if cfg.attributes.enable_gender and attrs.gender:
            bits.append(attrs.gender)
        if cfg.attributes.enable_age and attrs.age is not None:
            bits.append(age_to_bucket(attrs.age, cfg.attributes.age_buckets))
        if bits:
            lines.append(" ".join(bits))
        if cfg.attributes.enable_emotion and attrs.emotion:
            lines.append(attrs.emotion)
    return lines


def _blur_box(out: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    """Pixelate the face region in place so raw faces never reach the preview."""
    h, w = out.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    rw, rh = x2 - x1, y2 - y1
    if rw < 4 or rh < 4:
        return
    block = max(2, min(rw, rh) // 8)
    roi = out[y1:y2, x1:x2]
    small = roi[::block, ::block]
    tiled = np.repeat(np.repeat(small, block, axis=0), block, axis=1)
    out[y1:y2, x1:x2] = tiled[:rh, :rw]


def draw(frame: np.ndarray, tracked: List[Tuple[np.ndarray, TrackState]],
         cfg, fps: float = 0.0) -> np.ndarray:
    out = frame.copy()
    for bbox, state in tracked:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        if cfg.display.blur_faces:
            _blur_box(out, x1, y1, x2, y2)
        looking = state.cur_looking
        color = _GREEN if looking else _RED
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        tag = "LOOKING" if looking else "away"
        cv2.putText(out, tag, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        y = y2 + 16
        for line in _label_lines(state, cfg):
            cv2.putText(out, line, (x1, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, _WHITE, 1, cv2.LINE_AA)
            y += 16

    cv2.putText(out, f"{fps:4.1f} FPS", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, _WHITE, 2)
    return out
