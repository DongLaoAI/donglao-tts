
## Giọng có sẵn

Không cần ghi âm: có sẵn các giọng đặt tên, chọn bằng `preset:<id>`. Đây là giọng tổng hợp (không phải người thật). Xem danh sách bằng `donglaotts voices` hoặc `donglaotts.voices.presets()`.
```python
from donglaotts.voices import load_preset

voice = load_preset("hoang-nam")                      # numpy [frames, 64], không cần PyTorch
wav, info = tts.synthesize("Xin chào các bạn.", voice, seed=0)     # tts = CppTTS(...) như trên
```
{{presets_table}}
