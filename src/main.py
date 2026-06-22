"""Orchestration loop: OAK frames -> detect -> track -> attention/attributes -> sink.

Run:
    python3 src/main.py                 # live annotated preview
    python3 src/main.py --headless      # no window, data collection only
    python3 src/main.py --config path   # custom config
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional

import numpy as np

# Allow `python3 src/main.py` from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config, DEFAULT_CONFIG_PATH
from src.camera.oak_source import OakCamera, approx_intrinsics
from src.camera.video_source import VideoFileSource
from src.pipeline.face_detector import FaceDetector
from src.pipeline.head_pose import HeadPoseEstimator
from src.pipeline.attributes import AttributeEstimator
from src.tracking.tracker import IOUTracker
from src.analytics.events import AnalyticsManager
from src.storage.sink import EventSink


def sample_distance_m(depth: Optional[np.ndarray], bbox: np.ndarray,
                      color_shape) -> Optional[float]:
    """Median depth (metres) in the face box, scaled from color to depth coords."""
    if depth is None:
        return None
    dh, dw = depth.shape[:2]
    ch, cw = color_shape[:2]
    sx, sy = dw / float(cw), dh / float(ch)
    x1 = int(max(0, bbox[0] * sx)); x2 = int(min(dw, bbox[2] * sx))
    y1 = int(max(0, bbox[1] * sy)); y2 = int(min(dh, bbox[3] * sy))
    if x2 <= x1 or y2 <= y1:
        return None
    patch = depth[y1:y2, x1:x2]
    valid = patch[patch > 0]
    if valid.size == 0:
        return None
    return float(np.median(valid)) / 1000.0


def parse_args():
    p = argparse.ArgumentParser(description="Ad-attention analytics (Jetson + OAK-D-Lite)")
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    p.add_argument("--headless", action="store_true", help="disable the preview window")
    p.add_argument("--video", default=None, metavar="PATH",
                   help="run inference on a video file instead of the OAK camera")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.headless:
        cfg.display.show_preview = False

    print("[init] loading models (first run builds TensorRT engines; this can take minutes)...")
    detector = FaceDetector(cfg)
    head_pose = HeadPoseEstimator(cfg.attention)
    attributes = AttributeEstimator(cfg)
    tracker = IOUTracker(cfg)
    analytics = AnalyticsManager(cfg)
    sink = EventSink(cfg)
    print(f"[init] detector providers: {detector.model.active_providers}")

    throttle = max(1, cfg.attributes.throttle_frames)
    show = cfg.display.show_preview
    if show:
        import cv2  # local import so headless mode needs no GUI libs

    frame_idx = 0
    fps = 0.0
    last_t = time.time()

    source = VideoFileSource(args.video, cfg) if args.video else OakCamera(cfg)
    with source as cam:
        try:
            for frame in cam.frames():
                now = time.time()
                frame_idx += 1
                color = frame.color
                K = frame.intrinsics if frame.intrinsics is not None else \
                    approx_intrinsics(color.shape[1], color.shape[0])

                faces = detector.detect(color)
                boxes = [f.bbox for f in faces]
                result = tracker.update(boxes)

                tracked_for_view = []
                for track_id, det_idx in result.matched:
                    face = faces[det_idx]
                    state = analytics.ensure(track_id, now)
                    state.advance_time(now)

                    run_heavy = (state.last_pose is None) or (frame_idx % throttle == 0)
                    if run_heavy:
                        state.set_pose(head_pose.estimate(face.kps, K))
                        state.set_attrs(attributes.predict(color, face.bbox))
                        state.set_distance(
                            sample_distance_m(frame.depth, face.bbox, color.shape))

                    tracked_for_view.append((face.bbox, state))

                for tid in result.removed:
                    ev = analytics.finalize(tid)  # finalize at last-seen, not now
                    if ev is not None:
                        sink.write(ev.to_record(cfg))

                agg = analytics.maybe_aggregate(now)
                if agg is not None:
                    sink.write(agg)

                # FPS (exponential moving average).
                dt = now - last_t
                last_t = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt)

                if show:
                    from src.viz.overlay import draw
                    cv2.imshow(cfg.display.window_name, draw(color, tracked_for_view, cfg, fps))
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
        finally:
            events = analytics.flush_all(time.time())
            for ev in events:
                sink.write(ev.to_record(cfg))
            if cfg.analytics.mode == "aggregate":
                final_agg = analytics._summarize(time.time())
                if final_agg["viewers"]:
                    sink.write(final_agg)
            if show:
                cv2.destroyAllWindows()
            print(f"[exit] flushed {len(events)} pending event(s). Data in {cfg.storage.output_dir}")


if __name__ == "__main__":
    main()
