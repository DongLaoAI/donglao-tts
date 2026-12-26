
## Built-in voices

No recording needed: **{{VOICE_COUNT}} voices** are included; pass the voice `id` (for example `bich-tinh`), with no prefix and no file. They are synthetic (not real people) and ship with the `donglaotts` package. List them with `donglaotts voices` (filters: `--lang vi|en --gender female|male --region bac|trung|nam`) or `donglaotts.voices.voices()`; the full list is in [voices.json](https://github.com/DongLaoAI/donglao-tts/blob/main/src/donglaotts/voices/voices.json). A file with that name in the current folder takes priority over the id.

**List the voices that are available** (no PyTorch needed, just `pip install donglaotts`):

```bash
donglaotts voices                                              # all {{VOICE_COUNT}} voices: id, name, gender, language, region
donglaotts voices --lang vi --gender female --region bac       # filter: --lang vi|en  --gender female|male  --region bac|trung|nam
donglaotts voices --lang en                                    # the English voices
donglaotts voices | grep -i khanh                              # search by name
```
```python
from donglaotts.voices import voices, audio_path

north_male = [v for v in voices() if v["lang"] == "vi" and v["gender"] == "male" and v["region"] == "bac"]
for v in north_male[:5]:
    print(v["id"], v["name"], v["desc"])        # use v["id"] as the voice
print(audio_path(north_male[0]["id"]))          # MP3 preview of the first voice
```
The web UI (`donglaotts serve`) has a search box, filters and a ▶ preview button for every voice; REST: `GET /api/library`.

**Use a voice to speak:**

```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}")
voice = DongLaoTTS.load_voice("bich-tinh")      # just the id; instead of encode_voice(...)
tts.synthesize("Xin chào các bạn.", voice, seed=0).save("hello.wav")
```

{{presets_table}}
