
## Built-in voices

No recording needed: named voices are included, selected with `preset:<id>`. They are synthetic (not real people). List them with `donglaotts voices` or `donglaotts.voices.presets()`.
```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}")
voice = DongLaoTTS.load_voice("preset:hoang-nam")      # instead of encode_voice(...)
tts.synthesize("Xin chào các bạn.", voice, seed=0).save("hello.wav")
```
{{presets_table}}
