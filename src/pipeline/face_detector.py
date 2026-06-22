"""SCRFD face detection (bbox + score + 5 landmarks) on the Jetson GPU.

Post-processing follows the InsightFace SCRFD reference decode for the
`det_10g` model used in the buffalo_l pack (3 FPN strides, 2 anchors, with
keypoints). The model itself runs through the TensorRT execution provider.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from src.inference.trt_runner import TRTModel
from src.inference.onnx_static import ensure_static_input


@dataclass
class Face:
    bbox: np.ndarray        # (4,) float: x1, y1, x2, y2 in source-image pixels
    score: float
    kps: np.ndarray         # (5, 2) float: left-eye, right-eye, nose, l-mouth, r-mouth


def _round32(x: int) -> int:
    return max(32, int(round(x / 32.0)) * 32)


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, 0] + distance[:, i]
        py = points[:, 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


def _nms(dets: np.ndarray, thresh: float) -> List[int]:
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class FaceDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.score_thresh = cfg.detection.score_threshold
        self.nms_thresh = cfg.detection.nms_threshold
        self.min_face_px = cfg.detection.min_face_px

        # Fixed network input, aspect-matched to the camera preview, /32 aligned.
        in_w = _round32(cfg.camera.inference_width)
        in_h = _round32(int(cfg.camera.inference_width
                            * cfg.camera.preview_height / cfg.camera.preview_width))
        self.input_size = (in_w, in_h)  # (W, H)

        # Freeze the dynamic [1,3,?,?] input so the TensorRT EP can build an engine.
        model_path = ensure_static_input(
            cfg.detection.model, (1, 3, in_h, in_w), cfg.inference.trt_engine_cache_dir)
        self.model = TRTModel(model_path, cfg.inference)

        # SCRFD-10g topology (with keypoints).
        self._feat_stride_fpn = [8, 16, 32]
        self._fmc = 3
        self._num_anchors = 2
        self._use_kps = len(self.model.output_names) >= 9
        self._center_cache = {}

    def _anchor_centers(self, h: int, w: int, stride: int) -> np.ndarray:
        key = (h, w, stride)
        if key in self._center_cache:
            return self._center_cache[key]
        ac = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
        ac = (ac * stride).reshape((-1, 2))
        if self._num_anchors > 1:
            ac = np.stack([ac] * self._num_anchors, axis=1).reshape((-1, 2))
        self._center_cache[key] = ac
        return ac

    def detect(self, img: np.ndarray) -> List[Face]:
        in_w, in_h = self.input_size
        h0, w0 = img.shape[:2]

        # Resize keeping aspect ratio into a padded canvas (top-left aligned).
        im_ratio = h0 / float(w0)
        model_ratio = in_h / float(in_w)
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = int(new_h / im_ratio)
        else:
            new_w = in_w
            new_h = int(new_w * im_ratio)
        det_scale = new_h / float(h0)
        resized = cv2.resize(img, (new_w, new_h))
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        canvas[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.model.infer(blob.astype(np.float32))

        scores_list, bboxes_list, kpss_list = [], [], []
        for idx, stride in enumerate(self._feat_stride_fpn):
            scores = outs[idx].reshape(-1)
            bbox_preds = outs[idx + self._fmc].reshape(-1, 4) * stride
            gh, gw = in_h // stride, in_w // stride
            centers = self._anchor_centers(gh, gw, stride)

            pos = np.where(scores >= self.score_thresh)[0]
            if pos.size == 0:
                continue
            bboxes = _distance2bbox(centers, bbox_preds)
            scores_list.append(scores[pos])
            bboxes_list.append(bboxes[pos])
            if self._use_kps:
                kps_preds = outs[idx + self._fmc * 2].reshape(-1, 10) * stride
                kpss = _distance2kps(centers, kps_preds).reshape((-1, 5, 2))
                kpss_list.append(kpss[pos])

        if not scores_list:
            return []

        scores = np.concatenate(scores_list)
        bboxes = np.concatenate(bboxes_list) / det_scale
        order = scores.argsort()[::-1]
        dets = np.hstack([bboxes, scores[:, None]]).astype(np.float32)[order]
        keep = _nms(dets, self.nms_thresh)

        kpss = None
        if self._use_kps:
            kpss = (np.concatenate(kpss_list) / det_scale)[order]

        faces: List[Face] = []
        for k in keep:
            x1, y1, x2, y2, sc = dets[k]
            x1 = max(0.0, x1); y1 = max(0.0, y1)
            x2 = min(w0 - 1.0, x2); y2 = min(h0 - 1.0, y2)
            if (x2 - x1) < self.min_face_px or (y2 - y1) < self.min_face_px:
                continue
            faces.append(Face(
                bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
                score=float(sc),
                kps=(kpss[k] if kpss is not None else np.zeros((5, 2), np.float32)),
            ))
        return faces
