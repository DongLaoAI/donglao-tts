
## Giọng có sẵn

Không cần ghi âm: có sẵn các giọng đặt tên, chọn bằng `preset:<id>`. Đây là giọng tổng hợp (không phải người thật). Xem danh sách bằng `donglaotts voices` hoặc `donglaotts.voices.presets()`.
```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx")
voice = OnnxTTS.load_voice("preset:hoang-nam")        # thay cho encode_voice(...)
wav, info = tts.synthesize("Xin chào các bạn.", voice, seed=0)
```
{{presets_table}}
