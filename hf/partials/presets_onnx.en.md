
## Built-in voices

No recording needed: named voices are included, selected with `preset:<id>`. They are synthetic (not real people). List them with `donglaotts voices` or `donglaotts.voices.presets()`.
```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx")
voice = OnnxTTS.load_voice("preset:hoang-nam")        # instead of encode_voice(...)
wav, info = tts.synthesize("Xin chào các bạn.", voice, seed=0)
```
{{presets_table}}
