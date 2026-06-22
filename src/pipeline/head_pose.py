"""Head-pose-based attention: are the eyes/face oriented toward the ad?

Yaw/pitch/roll are recovered from the 5 SCRFD landmarks with `cv2.solvePnP`
against a generic 3D face model — no extra neural network. Because the camera
sits *beside* the ad, configurable yaw/pitch offsets define what "facing the
ad" means; the thresholds define how forgiving "looking" is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

# Generic 3D face model (millimetres) for the 5 SCRFD keypoints, in an
# image-aligned frame: X right, Y down, Z away from camera (into the face).
# Order matches SCRFD: left-eye, right-eye, nose, left-mouth, right-mouth.
MODEL_POINTS = np.array([
    (-32.0, -40.0, 35.0),   # left eye  (image-left)
    (32.0, -40.0, 35.0),    # right eye (image-right)
    (0.0, 0.0, 0.0),        # nose tip  (closest point)
    (-26.0, 35.0, 30.0),    # left mouth corner
    (26.0, 35.0, 30.0),     # right mouth corner
], dtype=np.float64)


@dataclass
class HeadPose:
    yaw: float            # degrees, + = turned to image-right
    pitch: float          # degrees, + = looking down
    roll: float           # degrees
    looking_at_ad: bool
    ok: bool              # False if the PnP solve failed


def _rotation_to_euler(R: np.ndarray):
    """Decompose a rotation matrix into (pitch, yaw, roll) in degrees."""
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(-R[2, 0], sy)
        roll = math.atan2(R[1, 0], R[0, 0])
    else:
        pitch = math.atan2(-R[1, 2], R[1, 1])
        yaw = math.atan2(-R[2, 0], sy)
        roll = 0.0
    return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)


def _euler_to_rotation(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """Inverse of _rotation_to_euler (used to synthesize poses in tests)."""
    p, y, r = map(math.radians, (pitch_deg, yaw_deg, roll_deg))
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class HeadPoseEstimator:
    def __init__(self, attention_cfg):
        self.cfg = attention_cfg

    def estimate(self, kps: np.ndarray, intrinsics: np.ndarray) -> HeadPose:
        image_points = np.ascontiguousarray(kps[:, :2], dtype=np.float64)
        # EPnP works with 5 points; ITERATIVE's DLT init needs >=6 for a
        # non-planar model, which would reject our 5-landmark set.
        ok, rvec, _ = cv2.solvePnP(
            MODEL_POINTS, image_points, intrinsics, np.zeros((4, 1)),
            flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            return HeadPose(0.0, 0.0, 0.0, False, ok=False)
        R, _ = cv2.Rodrigues(rvec)
        pitch, yaw, roll = _rotation_to_euler(R)
        looking = self._is_looking(yaw, pitch)
        return HeadPose(yaw=yaw, pitch=pitch, roll=roll, looking_at_ad=looking, ok=True)

    def _is_looking(self, yaw: float, pitch: float) -> bool:
        c = self.cfg
        return (abs(yaw - c.yaw_offset_deg) <= c.yaw_threshold_deg
                and abs(pitch - c.pitch_offset_deg) <= c.pitch_threshold_deg)


def project_landmarks(pitch: float, yaw: float, roll: float, intrinsics: np.ndarray,
                      distance_mm: float = 600.0) -> np.ndarray:
    """Project MODEL_POINTS to 2D for a given pose. Test helper for round-tripping."""
    R = _euler_to_rotation(pitch, yaw, roll)
    tvec = np.array([[0.0], [0.0], [distance_mm]])
    rvec, _ = cv2.Rodrigues(R)
    pts, _ = cv2.projectPoints(MODEL_POINTS, rvec, tvec, intrinsics, np.zeros((4, 1)))
    return pts.reshape(-1, 2)
