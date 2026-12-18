#!/usr/bin/env bash
# Full server install: Python package + C++ runtime + every model format, so that the web UI offers
# student / teacher (PyTorch), ONNX and GGUF f16 (recommended) / q8_0 / f32 right away.
#   bash scripts/install_server.sh            (run from anywhere; uses the active Python / virtualenv)
# Needs: python3 + pip, cmake and a C++17 compiler (apt install cmake build-essential), network access to Hugging Face.
set -euo pipefail
cd "$(dirname "$0")/.."

REPO=${DONGLAOTTS_REPO:-DongLao/DongLao-TTS-v1}
OUT=${DONGLAOTTS_WEIGHTS:-weights/v1}

for tool in cmake c++; do
  command -v "$tool" >/dev/null || { echo "error: '$tool' not found (apt install cmake build-essential)" >&2; exit 1; }
done

echo "==> 1/3 Python package (serve + onnx)"
python3 -m pip install -e ".[serve]"

echo "==> 2/3 C++ runtime (GGUF)"
(cd cpp && tools/build.sh native)
HOME_CPP="${DONGLAOTTS_HOME:-$HOME/.cache/donglaotts}/cpp"   # also found by a pip-installed (non-editable) donglaotts
mkdir -p "$HOME_CPP/tools" "$HOME_CPP/build-native"
cp cpp/tools/dtts_py.py "$HOME_CPP/tools/" && cp cpp/build-native/libdtts_c.so "$HOME_CPP/build-native/"

echo "==> 3/3 Weights -> $OUT (pytorch student+teacher, onnx, gguf f16/q8_0/f32)"
python3 -m donglaotts.cli download "$REPO" --out "$OUT" \
  --formats pytorch,onnx,f16-gguf,q8_0-gguf,f32-gguf --variants student,teacher

echo "done. Start the server:  donglaotts serve --weights $OUT"
