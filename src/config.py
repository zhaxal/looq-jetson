"""Load and validate config.yaml into a typed, attribute-access object."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.yaml")


def _abs(path: str) -> str:
    """Resolve a config-relative path against the project root."""
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


@dataclass
class CameraCfg:
    fps: int = 20
    preview_width: int = 1280
    preview_height: int = 720
    inference_width: int = 640
    enable_depth: bool = True


@dataclass
class InferenceCfg:
    providers: List[str] = field(default_factory=lambda: [
        "TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"])
    trt_fp16: bool = True
    trt_engine_cache_dir: str = "models/trt_cache"
    models_dir: str = "models"


@dataclass
class DetectionCfg:
    model: str = "models/scrfd_10g_bnkps.onnx"
    score_threshold: float = 0.5
    nms_threshold: float = 0.4
    min_face_px: int = 40


@dataclass
class AttributesCfg:
    throttle_frames: int = 8
    genderage_model: str = "models/genderage.onnx"
    emotion_model: str = "models/emotion-ferplus-8.onnx"
    age_buckets: List[int] = field(default_factory=lambda: [0, 12, 18, 25, 35, 45, 55, 65, 120])
    enable_age: bool = True
    enable_gender: bool = True
    enable_emotion: bool = True


@dataclass
class AttentionCfg:
    yaw_offset_deg: float = 0.0
    pitch_offset_deg: float = 0.0
    yaw_threshold_deg: float = 25.0
    pitch_threshold_deg: float = 20.0
    min_attention_seconds: float = 0.5


@dataclass
class TrackingCfg:
    max_disappeared_frames: int = 15
    iou_threshold: float = 0.3


@dataclass
class AnalyticsCfg:
    mode: str = "events"  # "events" | "aggregate"
    aggregate_interval_seconds: int = 300


@dataclass
class StorageCfg:
    formats: List[str] = field(default_factory=lambda: ["csv", "json"])
    output_dir: str = "data"
    csv_filename: str = "attention_events"
    json_filename: str = "attention_events"


@dataclass
class DisplayCfg:
    show_preview: bool = True
    window_name: str = "looq | ad attention (press q to quit)"
    blur_faces: bool = True


@dataclass
class Config:
    camera: CameraCfg = field(default_factory=CameraCfg)
    inference: InferenceCfg = field(default_factory=InferenceCfg)
    detection: DetectionCfg = field(default_factory=DetectionCfg)
    attributes: AttributesCfg = field(default_factory=AttributesCfg)
    attention: AttentionCfg = field(default_factory=AttentionCfg)
    tracking: TrackingCfg = field(default_factory=TrackingCfg)
    analytics: AnalyticsCfg = field(default_factory=AnalyticsCfg)
    storage: StorageCfg = field(default_factory=StorageCfg)
    display: DisplayCfg = field(default_factory=DisplayCfg)

    def resolve_paths(self) -> "Config":
        """Make all model/output paths absolute relative to the project root."""
        self.detection.model = _abs(self.detection.model)
        self.attributes.genderage_model = _abs(self.attributes.genderage_model)
        self.attributes.emotion_model = _abs(self.attributes.emotion_model)
        self.inference.trt_engine_cache_dir = _abs(self.inference.trt_engine_cache_dir)
        self.inference.models_dir = _abs(self.inference.models_dir)
        self.storage.output_dir = _abs(self.storage.output_dir)
        return self


def _build(cls, data: dict):
    """Instantiate a dataclass from a dict, ignoring unknown keys."""
    if not data:
        return cls()
    known = {f.name for f in cls.__dataclass_fields__.values()}
    return cls(**{k: v for k, v in data.items() if k in known})


def load_config(path: str = DEFAULT_CONFIG_PATH) -> Config:
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = Config(
        camera=_build(CameraCfg, raw.get("camera")),
        inference=_build(InferenceCfg, raw.get("inference")),
        detection=_build(DetectionCfg, raw.get("detection")),
        attributes=_build(AttributesCfg, raw.get("attributes")),
        attention=_build(AttentionCfg, raw.get("attention")),
        tracking=_build(TrackingCfg, raw.get("tracking")),
        analytics=_build(AnalyticsCfg, raw.get("analytics")),
        storage=_build(StorageCfg, raw.get("storage")),
        display=_build(DisplayCfg, raw.get("display")),
    )
    return cfg.resolve_paths()
