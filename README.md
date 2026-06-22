# looq-jetson — Privacy-preserving ad-attention analytics

Edge analytics for a digital advertisement. An **OAK-D-Lite** camera mounted beside an ad
streams video to a **Jetson Orin Nano**, which measures audience engagement entirely on-device:

- **Face detection** (SCRFD, with 5 facial landmarks)
- **Attention** — is the person looking at the ad? (head pose via `solvePnP`)
- **Demographics** — estimated age bucket, gender, dominant emotion
- **Anonymized data collection** — CSV/JSON event logs, no images, no identity

All neural-network inference runs on the Jetson **GPU via TensorRT** (through onnxruntime's
TensorRT execution provider). The OAK-D-Lite is used purely as the camera/frame source.

## Privacy guarantees

This system is designed to collect useful analytics **without compromising users**:

- **No images are ever written to disk.** Frames and face crops exist only in RAM.
- **No identity / no re-identification.** Tracking is motion-only (IOU/centroid) with *no*
  appearance embeddings and *no* face-recognition model. Track IDs are ephemeral and reset
  every run — they are never persisted as identity.
- **Edge-only.** Nothing is sent to the cloud.
- **Minimized output.** Each record contains only: timestamp, ephemeral track id, age *bucket*
  (not exact age), gender, dominant emotion, looked-at-ad flag, and attention duration. Any
  attribute can be disabled in `config.yaml`. An `aggregate` mode emits only periodic histogram
  counts with no per-person rows.

> Compliance note: anonymized aggregate demographic data with no stored biometric templates or
> images is generally treated as non-PII, but local laws vary. Display clear signage that
> anonymous audience measurement is in use, and review GDPR/your local regulations before deployment.

## Hardware / software target

- Jetson Orin Nano, JetPack 5 (L4T R35.x), Python 3.8, CUDA 11.4, OpenCV 4.5.4 (system build)
- OAK-D-Lite (USB, Luxonis/Movidius vendor `03e7`)

## Setup

```bash
# 1. System + Python deps, swap, udev rules, onnxruntime-gpu Jetson wheel
bash install/setup_jetson.sh

# 2. Download ONNX models into models/
bash install/download_models.sh
```

`onnxruntime-gpu` is **not** installed from PyPI (no aarch64/Jetson binary there) — the setup
script pulls the JetPack-5 / Python-3.8 wheel from the NVIDIA Jetson Zoo.

## Run

```bash
# Live annotated preview (development / tuning)
python3 src/main.py

# Headless (deployment) — collect data, no window
python3 src/main.py --headless

# Custom config
python3 src/main.py --config /path/to/config.yaml
```

Press `q` in the preview window to quit (events are flushed on exit).

## Verify

```bash
python3 tests/smoke_camera.py       # OAK RGB preview only
python3 tests/smoke_inference.py    # prints ORT providers + SCRFD detections
pytest tests/                       # head-pose + sink unit tests
```

## Tuning

Edit `config.yaml`. The most important knobs:

- `attention.yaw_offset_deg` / `pitch_offset_deg` — because the camera is *beside* the ad,
  set these so that "facing the ad" reads as ~0°. Calibrate on-site.
- `attention.*_threshold_deg` — how forgiving "looking" is.
- `attributes.throttle_frames` — raise to lower GPU load (classifiers run every N frames).
- `detection.score_threshold` / `min_face_px` — sensitivity / minimum face size.

## Layout

```
src/
  camera/oak_source.py      DepthAI RGB (+depth) -> host frames
  inference/trt_runner.py   onnxruntime session (TensorRT EP) wrapper
  pipeline/face_detector.py SCRFD detection + 5 landmarks
  pipeline/head_pose.py     solvePnP -> yaw/pitch -> looking_at_ad
  pipeline/attributes.py    age/gender + emotion classifiers
  tracking/tracker.py       motion-only tracker, ephemeral ids, dwell timers
  analytics/events.py       per-track aggregation -> AttentionEvent
  storage/sink.py           anonymized CSV/JSON writers (no images)
  viz/overlay.py            preview overlays
  main.py                   orchestration loop
```
