
## Built-in voices

No recording needed: **{{VOICE_COUNT}} voices** are included; pass the voice `id` (for example `bich-tinh`), with no prefix and no file. They are synthetic (not real people) and ship with the `donglaotts` package. List them with `donglaotts voices` (filters: `--lang vi|en --gender female|male --region bac|trung|nam`) or `donglaotts.voices.voices()`; the full list is in [voices.json](https://github.com/DongLaoAI/donglao-tts/blob/main/src/donglaotts/voices/voices.json). A file with that name in the current folder takes priority over the id.

```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}")
voice = DongLaoTTS.load_voice("bich-tinh")      # just the id; instead of encode_voice(...)
tts.synthesize("Xin chào các bạn.", voice, seed=0).save("hello.wav")
```

{{presets_table}}
