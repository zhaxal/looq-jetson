"""OAK-D-Lite frame source via DepthAI.

The OAK is used only as a camera: it streams the color frame (and, optionally,
an RGB-aligned depth map for distance estimation) to the Jetson host. No neural
networks run on the device — all inference happens on the Jetson GPU.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    import depthai as dai
except ImportError:  # allows unit tests / docs to import without the lib present
    dai = None


@dataclass
class Frame:
    """A single captured moment from the camera."""
    color: np.ndarray                 # HxWx3 BGR uint8
    depth: Optional[np.ndarray]       # HxW uint16 millimetres, RGB-aligned, or None
    intrinsics: Optional[np.ndarray]  # 3x3 camera matrix for the color stream, or None


class OakCamera:
    """Context manager that yields synchronized color (+depth) frames."""

    def __init__(self, cfg):
        if dai is None:
            raise RuntimeError("depthai is not installed; run install/setup_jetson.sh")
        self.cfg = cfg
        self._device: Optional["dai.Device"] = None
        self._q_color = None
        self._q_depth = None
        self._intrinsics: Optional[np.ndarray] = None

    # -- pipeline ----------------------------------------------------------
    def _build_pipeline(self) -> "dai.Pipeline":
        c = self.cfg.camera
        pipeline = dai.Pipeline()

        cam = pipeline.create(dai.node.ColorCamera)
        cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        cam.setInterleaved(False)
        cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
        cam.setPreviewKeepAspectRatio(True)
        cam.setPreviewSize(c.preview_width, c.preview_height)
        cam.setFps(c.fps)

        xout_color = pipeline.create(dai.node.XLinkOut)
        xout_color.setStreamName("color")
        cam.preview.link(xout_color.input)

        if c.enable_depth:
            mono_l = pipeline.create(dai.node.MonoCamera)
            mono_r = pipeline.create(dai.node.MonoCamera)
            mono_l.setResolution(dai.MonoCameraProperties.SensorResolution.THE_480_P)
            mono_r.setResolution(dai.MonoCameraProperties.SensorResolution.THE_480_P)
            mono_l.setBoardSocket(dai.CameraBoardSocket.CAM_B)
            mono_r.setBoardSocket(dai.CameraBoardSocket.CAM_C)

            stereo = pipeline.create(dai.node.StereoDepth)
            stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
            stereo.setLeftRightCheck(True)
            stereo.setSubpixel(False)
            stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)  # align depth to color
            mono_l.out.link(stereo.left)
            mono_r.out.link(stereo.right)

            xout_depth = pipeline.create(dai.node.XLinkOut)
            xout_depth.setStreamName("depth")
            stereo.depth.link(xout_depth.input)

        return pipeline

    # -- intrinsics --------------------------------------------------------
    def _read_intrinsics(self, device, width: int, height: int) -> Optional[np.ndarray]:
        try:
            calib = device.readCalibration()
            M = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, width, height)
            return np.array(M, dtype=np.float64)
        except Exception:
            return None  # head_pose falls back to an approximate intrinsic matrix

    # -- lifecycle ---------------------------------------------------------
    def __enter__(self) -> "OakCamera":
        self._device = dai.Device(self._build_pipeline())
        self._q_color = self._device.getOutputQueue("color", maxSize=4, blocking=False)
        if self.cfg.camera.enable_depth:
            self._q_depth = self._device.getOutputQueue("depth", maxSize=4, blocking=False)
        self._intrinsics = self._read_intrinsics(
            self._device, self.cfg.camera.preview_width, self.cfg.camera.preview_height)
        return self

    def __exit__(self, *exc) -> None:
        if self._device is not None:
            self._device.close()
            self._device = None

    # -- capture -----------------------------------------------------------
    def frames(self):
        """Generator yielding Frame objects until the device is closed."""
        while True:
            in_color = self._q_color.get()           # blocks for next color frame
            color = in_color.getCvFrame()
            depth = None
            if self._q_depth is not None:
                in_depth = self._q_depth.tryGet()     # latest depth, non-blocking
                if in_depth is not None:
                    depth = in_depth.getFrame()
            yield Frame(color=color, depth=depth, intrinsics=self._intrinsics)


def approx_intrinsics(width: int, height: int) -> np.ndarray:
    """Fallback pinhole intrinsics when device calibration is unavailable.

    Assumes ~60-deg horizontal FOV and a centered principal point.
    """
    f = 0.9 * width  # rough focal length in pixels
    return np.array([[f, 0, width / 2.0],
                     [0, f, height / 2.0],
                     [0, 0, 1.0]], dtype=np.float64)
