## Create a voice prompt

A **voice prompt** is your reference recording, encoded; the model uses up to **5 seconds**, ended at the nearest pause so it never stops mid-word (leading silence is removed). Do it once per voice, then reuse it.

- Record 3-10 seconds of **one speaker**, speaking right from the start (no long silence at the beginning).
- Close-mic, quiet room, no music, no echo: noise in the clip carries into the generated voice.
- wav, flac, ogg or mp3 all work.
- Use only voices of people who consented.

```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx")
voice = tts.encode_voice("my_voice.wav")               # about 0.55 s
OnnxTTS.save_voice("my_voice.npy", voice)              # next time: voice = OnnxTTS.load_voice("my_voice.npy")
```
