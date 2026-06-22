#!/usr/bin/env bash
# Setup for the looq-jetson ad-attention system on a Jetson Orin Nano (JetPack 5).
# Idempotent where possible. Run from anywhere: `bash install/setup_jetson.sh`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT"

log() { printf '\n\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }

# ---------------------------------------------------------------------------
# 1. OpenBLAS core type — required for numpy/scipy to work on Tegra ARM cores.
# ---------------------------------------------------------------------------
log "Configuring OPENBLAS_CORETYPE=ARMV8 (persisted in ~/.bashrc)"
if ! grep -q "OPENBLAS_CORETYPE=ARMV8" "$HOME/.bashrc" 2>/dev/null; then
  echo 'export OPENBLAS_CORETYPE=ARMV8' >> "$HOME/.bashrc"
fi
export OPENBLAS_CORETYPE=ARMV8

# ---------------------------------------------------------------------------
# 2. Swap — model loading + first-run TensorRT engine builds are memory-hungry.
# ---------------------------------------------------------------------------
SWAPFILE=/var/swapfile
if ! swapon --show | grep -q "$SWAPFILE"; then
  log "Creating 4G swap at $SWAPFILE"
  sudo fallocate -l 4G "$SWAPFILE"
  sudo chmod 600 "$SWAPFILE"
  sudo mkswap "$SWAPFILE"
  sudo swapon "$SWAPFILE"
  if ! grep -q "$SWAPFILE" /etc/fstab; then
    echo "$SWAPFILE none swap sw 0 0" | sudo tee -a /etc/fstab >/dev/null
  fi
else
  log "Swap already configured; skipping"
fi

# ---------------------------------------------------------------------------
# 3. udev rule for OAK-D-Lite USB access (no sudo needed to open the device).
# ---------------------------------------------------------------------------
log "Installing Luxonis udev rule"
sudo cp "$HERE/99-luxonis.rules" /etc/udev/rules.d/99-luxonis.rules
sudo udevadm control --reload-rules
sudo udevadm trigger
warn "Unplug and replug the OAK-D-Lite once for the new udev rule to take effect."

# ---------------------------------------------------------------------------
# 4. System packages used by depthai / opencv display.
# ---------------------------------------------------------------------------
log "Installing system packages"
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends \
  python3-pip libusb-1.0-0-dev

python3 -m pip install --upgrade pip setuptools wheel

# ---------------------------------------------------------------------------
# 5. Python deps (everything EXCEPT onnxruntime-gpu, handled separately below).
# ---------------------------------------------------------------------------
log "Installing Python dependencies (requirements.txt)"
python3 -m pip install -r requirements.txt

# ---------------------------------------------------------------------------
# 6. onnxruntime-gpu — Jetson build (NOT on PyPI for aarch64).
#    Primary: jetson-ai-lab prebuilt wheel index for JetPack 5 / CUDA 11.4.
#    If it fails, follow the manual fallback printed below.
# ---------------------------------------------------------------------------
log "Installing onnxruntime-gpu (Jetson / JetPack 5 wheel)"
if python3 -c "import onnxruntime" 2>/dev/null; then
  log "onnxruntime already importable; skipping install"
else
  set +e
  python3 -m pip install onnxruntime-gpu \
    --index-url https://pypi.jetson-ai-lab.io/jp5/cu114
  ORT_RC=$?
  set -e
  if [ "$ORT_RC" -ne 0 ]; then
    warn "Automatic onnxruntime-gpu install failed."
    warn "Install the JetPack-5 / Python-3.8 / CUDA-11.4 wheel manually:"
    warn "  - Jetson Zoo:        https://elinux.org/Jetson_Zoo#ONNX_Runtime"
    warn "  - jetson-ai-lab idx: https://pypi.jetson-ai-lab.io/jp5/cu114"
    warn "Then re-run this script (it will skip the steps already done)."
  fi
fi

# ---------------------------------------------------------------------------
# 7. Verify execution providers.
# ---------------------------------------------------------------------------
log "Verifying onnxruntime execution providers"
python3 - <<'PY' || warn "Could not verify ORT providers — see step 6."
import onnxruntime as ort
provs = ort.get_available_providers()
print("onnxruntime", ort.__version__, "providers:", provs)
assert "CUDAExecutionProvider" in provs, "CUDA EP missing — wrong wheel installed"
if "TensorrtExecutionProvider" not in provs:
    print("[warn] TensorRT EP not present; pipeline will fall back to CUDA EP.")
PY

log "Setup complete. Next: bash install/download_models.sh"
echo "Open a new shell (or 'source ~/.bashrc') so OPENBLAS_CORETYPE is set."
