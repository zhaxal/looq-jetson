#!/usr/bin/env bash
# Download the ONNX models into models/. Sources + licenses:
#   - SCRFD det_10g (bbox + 5 landmarks) and genderage: InsightFace "buffalo_l"
#     pack (MIT, non-commercial research license — review before commercial use).
#   - emotion-ferplus-8: ONNX Model Zoo (MIT).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
MODELS="$ROOT/models"
mkdir -p "$MODELS" "$MODELS/trt_cache"

log() { printf '\n\033[1;36m==>\033[0m %s\n' "$*"; }

# ---------------------------------------------------------------------------
# 1. InsightFace buffalo_l -> SCRFD detector + genderage.
#    Fetched directly as the public release zip so this step needs neither
#    insightface nor onnxruntime installed (insightface imports onnxruntime at
#    import time, which isn't available until setup completes).
# ---------------------------------------------------------------------------
BUFFALO_URL="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
ZIP=/tmp/buffalo_l.zip
if [ ! -s "$MODELS/scrfd_10g_bnkps.onnx" ] || [ ! -s "$MODELS/genderage.onnx" ]; then
  log "Fetching InsightFace buffalo_l pack (SCRFD + genderage)"
  wget -q --show-progress -O "$ZIP" "$BUFFALO_URL"
  python3 - "$ZIP" "$MODELS" <<'PY'
import os, shutil, sys, zipfile
zip_path, models_dir = sys.argv[1], sys.argv[2]
copies = {
    'det_10g.onnx': 'scrfd_10g_bnkps.onnx',   # SCRFD-10GF, outputs 5 keypoints
    'genderage.onnx': 'genderage.onnx',
}
with zipfile.ZipFile(zip_path) as z:
    for name in z.namelist():
        base = os.path.basename(name)
        if base in copies and not name.endswith('/'):
            with z.open(name) as src, open(os.path.join(models_dir, copies[base]), 'wb') as dst:
                shutil.copyfileobj(src, dst)
            print("extracted", copies[base])
PY
else
  log "SCRFD + genderage already present; skipping"
fi

# ---------------------------------------------------------------------------
# 2. emotion-ferplus-8 (ONNX Model Zoo). Try mirrors in order.
# ---------------------------------------------------------------------------
EMOTION="$MODELS/emotion-ferplus-8.onnx"
if [ -s "$EMOTION" ]; then
  log "emotion model already present; skipping"
else
  log "Downloading emotion-ferplus-8.onnx"
  URLS=(
    "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
    "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
  )
  ok=0
  for u in "${URLS[@]}"; do
    if wget -q --show-progress -O "$EMOTION" "$u"; then
      # LFS pointers are tiny text files; a real model is >1MB.
      if [ "$(stat -c%s "$EMOTION")" -gt 1000000 ]; then ok=1; break; fi
    fi
  done
  if [ "$ok" -ne 1 ]; then
    rm -f "$EMOTION"
    echo "[warn] Could not auto-download emotion model. Download emotion-ferplus-8.onnx"
    echo "       manually from the ONNX Model Zoo into $MODELS/ and re-run."
    exit 1
  fi
fi

log "Models ready in $MODELS:"
ls -lh "$MODELS"/*.onnx
