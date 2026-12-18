
## Giọng có sẵn

Không cần ghi âm: có sẵn **{{VOICE_COUNT}} giọng**, chỉ cần truyền `id` của giọng (ví dụ `bich-tinh`), không cần tiền tố hay file nào. Đây là giọng tổng hợp (không phải người thật), đi kèm gói `donglaotts`. Xem danh sách bằng `donglaotts voices` (lọc: `--lang vi|en --gender female|male --region bac|trung|nam`) hoặc `donglaotts.voices.voices()`; toàn bộ nằm trong [voices.json](https://github.com/DongLaoAI/donglao-tts/blob/main/src/donglaotts/voices/voices.json). Nếu thư mục hiện tại có file trùng tên thì file đó được ưu tiên.

```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}")
voice = DongLaoTTS.load_voice("bich-tinh")      # chỉ cần id; thay cho encode_voice(...)
tts.synthesize("Xin chào các bạn.", voice, seed=0).save("hello.wav")
```

{{presets_table}}
