"""Writes voice_reference.npy with the ONNX encoder:  python tests/make_voice_reference.py [ONNX repo or folder]
Needs `pip install "donglaotts[onnx]" pytest`."""

import sys
from pathlib import Path

from donglaotts.onnx import VoiceEncoder
from test_rust_tts import recording

encoder = VoiceEncoder.from_pretrained(sys.argv[1] if len(sys.argv) > 1 else "DongLao/DongLao-TTS-v1-onnx")
VoiceEncoder.save_voice(Path(__file__).with_name("voice_reference.npy"), encoder.encode(recording(), 24_000))
