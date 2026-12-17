
## Built-in voices

No recording needed: named voices are included, selected with `preset:<id>`. They are synthetic (not real people). List them with `donglaotts voices` or `donglaotts.voices.presets()`.
```python
from donglaotts.voices import load_preset

voice = load_preset("hoang-nam")                      # numpy [frames, 64], no PyTorch needed
wav, info = tts.synthesize("Xin chào các bạn.", voice, seed=0)     # tts = CppTTS(...) as above
```
{{presets_table}}
