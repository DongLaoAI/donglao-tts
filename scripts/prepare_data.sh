#!/usr/bin/env bash
# Manifest -> trainable dataset:  scripts/prepare_data.sh data/my.jsonl data/my <hf-ctc-model> [device]
# Output: data/my/{pack/, train_packed.jsonl, valid_aligned.jsonl, phones_train.*, phones_valid.*}
set -euo pipefail
MANIFEST=${1:?usage: prepare_data.sh MANIFEST.jsonl OUT_DIR CTC_MODEL [DEVICE]}
OUT=${2:?OUT_DIR}
MODEL=${3:?CTC_MODEL (a char-level Hugging Face Wav2Vec2ForCTC for your language)}
DEVICE=${4:-cuda}
mkdir -p "$OUT"
donglaotts align "$MANIFEST" "$OUT/aligned.jsonl" --model "$MODEL" --device "$DEVICE" --resume
donglaotts pack "$OUT/aligned.jsonl" --out "$OUT"
donglaotts phonemize --train "$OUT/train_packed.jsonl" --out-train "$OUT/phones_train" \
                     --valid "$OUT/valid_aligned.jsonl" --out-valid "$OUT/phones_valid"
echo "done: point configs/train/*.yaml at $OUT"
