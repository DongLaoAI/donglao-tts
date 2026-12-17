#!/usr/bin/env bash
# Training checkpoints -> release folder (safetensors fp32/bf16, .pt, config, codec):
#   scripts/release.sh runs/teacher/checkpoint_00400000.pt runs/student/checkpoint_00200000.pt weights/mine
set -euo pipefail
donglaotts export --teacher "${1:?teacher .pt}" --student "${2:?student .pt}" --out "${3:?out dir}"
