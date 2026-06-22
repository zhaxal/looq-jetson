"""Round-trip test: project landmarks at a known pose, then recover it."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import AttentionCfg
from src.camera.oak_source import approx_intrinsics
from src.pipeline.head_pose import HeadPoseEstimator, project_landmarks

K = approx_intrinsics(1280, 720)


def _estimator(**overrides):
    cfg = AttentionCfg(yaw_threshold_deg=25.0, pitch_threshold_deg=20.0)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return HeadPoseEstimator(cfg)


@pytest.mark.parametrize("pitch,yaw,roll", [
    (0, 0, 0),
    (0, 30, 0),
    (0, -30, 0),
    (15, 0, 0),
    (-15, 0, 0),
    (5, 10, 8),
])
def test_pose_roundtrip(pitch, yaw, roll):
    kps = project_landmarks(pitch, yaw, roll, K)
    pose = _estimator().estimate(kps, K)
    assert pose.ok
    assert pose.yaw == pytest.approx(yaw, abs=5.0)
    assert pose.pitch == pytest.approx(pitch, abs=5.0)


def test_frontal_is_looking():
    kps = project_landmarks(0, 0, 0, K)
    assert _estimator().estimate(kps, K).looking_at_ad is True


def test_turned_away_is_not_looking():
    kps = project_landmarks(0, 60, 0, K)
    assert _estimator().estimate(kps, K).looking_at_ad is False


def test_offset_shifts_attention_center():
    # Camera beside the ad: a +35 deg yaw is "facing the ad" once offset applied.
    kps = project_landmarks(0, 35, 0, K)
    est = _estimator(yaw_offset_deg=35.0, yaw_threshold_deg=15.0)
    assert est.estimate(kps, K).looking_at_ad is True
