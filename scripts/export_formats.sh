#!/usr/bin/env bash
# PyTorch release -> ONNX + GGUF (student), laid out for the Hugging Face repo:
#   scripts/export_formats.sh [weights/v1]
#   weights/v1/onnx/student/*   weights/v1/gguf/student/student-{f32,f16,q8_0}.gguf
set -euo pipefail
W=$(realpath "${1:-weights/v1}")
donglaotts export-onnx --weights "$W"
mkdir -p "$W/gguf/student"
cd "$(dirname "$0")/../cpp"
python3 tools/convert_gguf.py --models "$W/onnx/student" --out "$W/gguf/student/student-f32.gguf"
python3 tools/convert_gguf.py --models "$W/onnx/student" --out "$W/gguf/student/student-f16.gguf" --lm-type f16 --dec-type f16
python3 tools/convert_gguf.py --models "$W/onnx/student" --out "$W/gguf/student/student-q8_0.gguf" --lm-type q8_0 --head-type f16 --dec-type f16
