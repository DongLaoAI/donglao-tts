#!/usr/bin/env python3
"""text lines -> phoneme lines for dtts_cli (--phonemes-file). Uses the same frontend as the ONNX runtime (sea-g2p), so ids are identical.
python3 tools/phonemize.py texts.txt [phonemes.json] > lines.txt        (one text per line; output: phonemes <TAB> seed)
"""

import sys
from pathlib import Path

from donglaotts.onnx.frontend import PhonemeFrontend

vocab = (
    sys.argv[2]
    if len(sys.argv) > 2
    else Path(__file__).resolve().parents[2] / "weights" / "v1" / "pytorch" / "phonemes.json"
)
fe = PhonemeFrontend(vocab)
src = open(sys.argv[1], encoding="utf-8") if len(sys.argv) > 1 and sys.argv[1] != "-" else sys.stdin
for i, line in enumerate(src):
    t = line.strip()
    if t:
        print(f"{fe.phonemize(fe.prepare(t))}\t{i}")
