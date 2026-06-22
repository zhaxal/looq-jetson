"""Motion-only multi-face tracker (greedy IOU association).

Deliberately uses NO appearance features / embeddings — only box overlap — so
the system cannot re-identify a person across sessions. Track IDs are ephemeral
integers reset every run and are never stored as identity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    xx1 = max(a[0], b[0]); yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2]); yy2 = min(a[3], b[3])
    w = max(0.0, xx2 - xx1); h = max(0.0, yy2 - yy1)
    inter = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray
    disappeared: int = 0


@dataclass
class UpdateResult:
    # (track_id, detection_index) for detections matched to a track this frame.
    matched: List[Tuple[int, int]] = field(default_factory=list)
    removed: List[int] = field(default_factory=list)  # track_ids dropped this frame


class IOUTracker:
    def __init__(self, cfg):
        self.iou_threshold = cfg.tracking.iou_threshold
        self.max_disappeared = cfg.tracking.max_disappeared_frames
        self._tracks: List[Track] = []
        self._next_id = 0

    @property
    def tracks(self) -> List[Track]:
        return self._tracks

    def update(self, boxes: List[np.ndarray]) -> UpdateResult:
        result = UpdateResult()

        if not self._tracks:
            for di, box in enumerate(boxes):
                self._spawn(box)
                result.matched.append((self._tracks[-1].track_id, di))
            return result

        # Build IOU matrix (tracks x detections) and match greedily.
        pairs = []
        for ti, trk in enumerate(self._tracks):
            for di, box in enumerate(boxes):
                iou = _iou(trk.bbox, box)
                if iou >= self.iou_threshold:
                    pairs.append((iou, ti, di))
        pairs.sort(reverse=True)

        used_tracks, used_dets = set(), set()
        for iou, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti); used_dets.add(di)
            trk = self._tracks[ti]
            trk.bbox = boxes[di]
            trk.disappeared = 0
            result.matched.append((trk.track_id, di))

        # Unmatched detections -> new tracks.
        for di, box in enumerate(boxes):
            if di not in used_dets:
                self._spawn(box)
                result.matched.append((self._tracks[-1].track_id, di))

        # Unmatched tracks -> age out, removing the stale ones.
        survivors = []
        for ti, trk in enumerate(self._tracks):
            if ti in used_tracks:
                survivors.append(trk)
                continue
            trk.disappeared += 1
            if trk.disappeared > self.max_disappeared:
                result.removed.append(trk.track_id)
            else:
                survivors.append(trk)
        self._tracks = survivors
        return result

    def _spawn(self, box: np.ndarray) -> None:
        self._tracks.append(Track(track_id=self._next_id, bbox=np.asarray(box, np.float32)))
        self._next_id += 1
