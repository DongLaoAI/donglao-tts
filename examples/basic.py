"""Synthesise one sentence:  python examples/basic.py my_voice.wav "Xin chào, let's start." out.wav"""

import sys

from donglaotts import DongLaoTTS

ref, text, out = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "out.wav"
tts = DongLaoTTS.from_pretrained("weights/v1")  # variant="teacher" for the best quality
result = tts.synthesize(text, tts.encode_voice(ref), seed=0)
result.save(out)
print(f"{out}: {result.duration:.2f}s, eos_fired={result.eos_fired}")
