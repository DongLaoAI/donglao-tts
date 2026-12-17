## Create a voice prompt

A **voice prompt** is your reference recording, encoded; the model uses up to **5 seconds**, ended at the nearest pause so it never stops mid-word (leading silence is removed). Do it once per voice, then reuse it.

- Record 3-10 seconds of **one speaker**, speaking right from the start (no long silence at the beginning).
- Close-mic, quiet room, no music, no echo: noise in the clip carries into the generated voice.
- wav, flac, ogg or mp3 all work.
- Use only voices of people who consented.

The voice encoder is **not** in the GGUF file. `VoiceEncoder` downloads only the **three ONNX encoder files** (about 312 MiB, not the whole ONNX repo) and needs no PyTorch (`pip install "donglaotts[onnx]"`):
```python
from donglaotts.onnx import VoiceEncoder

enc = VoiceEncoder.from_pretrained("{{BASE}}-onnx")          # fetches only config.json, encoder.onnx, encoder.weights
voice = enc.encode("my_voice.wav")                           # numpy [frames, 64], about 0.55 s
VoiceEncoder.save_voice("voice.npy", voice)                  # next time: voice = np.load("voice.npy")
```
The `voice.npy` file works with `dtts_cli` and the Python API below.
