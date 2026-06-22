"""Smoke test: stream the OAK-D-Lite color (+depth) to a window. No inference.

Run: python3 tests/smoke_camera.py   (press q to quit)
Confirms DepthAI install, udev permissions, and USB connectivity.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.camera.oak_source import OakCamera


def main():
    cfg = load_config()
    print("[smoke] opening OAK-D-Lite...")
    with OakCamera(cfg) as cam:
        print("[smoke] intrinsics:",
              "device" if cam._intrinsics is not None else "approx fallback")
        for frame in cam.frames():
            view = frame.color
            if frame.depth is not None:
                d = cv2.normalize(frame.depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                d = cv2.applyColorMap(d, cv2.COLORMAP_JET)
                d = cv2.resize(d, (view.shape[1], view.shape[0]))
                view = np.hstack([view, d])
            cv2.imshow("OAK smoke (q to quit)", view)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
