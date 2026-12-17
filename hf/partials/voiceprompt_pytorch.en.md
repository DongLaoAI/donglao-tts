## Create a voice prompt

A **voice prompt** is your reference recording, encoded; the model uses up to **5 seconds**, ended at the nearest pause so it never stops mid-word (leading silence is removed). Do it once per voice, then reuse it.

- Record 3-10 seconds of **one speaker**, speaking right from the start (no long silence at the beginning).
- Close-mic, quiet room, no music, no echo: noise in the clip carries into the generated voice.
- wav, flac, ogg or mp3 all work.
- Use only voices of people who consented.

```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}")
voice = tts.encode_voice("my_voice.wav")
DongLaoTTS.save_voice("my_voice.npy", voice)           # next time: voice = DongLaoTTS.load_voice("my_voice.npy")
```
Command line: `donglaotts say "Xin chào" --voice my_voice.wav --save-voice my_voice.npy`. Web UI / REST: upload the recording in *Voices* (or `POST /api/voices`) to store the voice under a name.
