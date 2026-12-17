"""Many lines of text, one voice, one wav each:  python examples/batch.py my_voice.wav lines.txt outdir"""

import sys
from pathlib import Path

from donglaotts import DongLaoTTS

ref, lines, outdir = sys.argv[1], Path(sys.argv[2]).read_text().splitlines(), Path(sys.argv[3])
outdir.mkdir(parents=True, exist_ok=True)
tts = DongLaoTTS.from_pretrained("weights/v1")
voice = tts.encode_voice(ref)  # encode once, reuse
for i, line in enumerate(filter(str.strip, lines)):
    tts.synthesize(line, voice, seed=i).save(outdir / f"{i:04d}.wav")
