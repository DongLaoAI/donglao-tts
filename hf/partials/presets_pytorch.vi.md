
## Giọng có sẵn

Không cần ghi âm: có sẵn các giọng đặt tên, chọn bằng `preset:<id>`. Đây là giọng tổng hợp (không phải người thật). Xem danh sách bằng `donglaotts voices` hoặc `donglaotts.voices.presets()`.
```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}")
voice = DongLaoTTS.load_voice("preset:hoang-nam")      # thay cho encode_voice(...)
tts.synthesize("Xin chào các bạn.", voice, seed=0).save("hello.wav")
```
{{presets_table}}
