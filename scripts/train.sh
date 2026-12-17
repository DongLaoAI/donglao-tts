#!/usr/bin/env bash
# Train in the background, resumable:  scripts/train.sh configs/train/teacher.yaml [NUM_GPUS]
# Log: <run>.log next to the config name under runs/.  Re-run the same command to resume.
set -euo pipefail
CONFIG=${1:?usage: train.sh CONFIG.yaml [NUM_GPUS]}
GPUS=${2:-1}
mkdir -p runs
LOG=runs/$(basename "$CONFIG" .yaml).log
if [ "$GPUS" -gt 1 ]; then
  nohup torchrun --nproc-per-node "$GPUS" -m donglaotts.training.train "$CONFIG" >>"$LOG" 2>&1 &
else
  nohup donglaotts train "$CONFIG" >>"$LOG" 2>&1 &
fi
echo "started pid $! ; tail -f $LOG"
