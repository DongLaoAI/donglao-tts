
## Giọng có sẵn

Không cần ghi âm: có sẵn **{{VOICE_COUNT}} giọng**, chỉ cần truyền `id` của giọng (ví dụ `bich-tinh`), không cần tiền tố hay file nào. Đây là giọng tổng hợp (không phải người thật), đi kèm gói `donglaotts`. Xem danh sách bằng `donglaotts voices` (lọc: `--lang vi|en --gender female|male --region bac|trung|nam`) hoặc `donglaotts.voices.voices()`; toàn bộ nằm trong [voices.json](https://github.com/DongLaoAI/donglao-tts/blob/main/src/donglaotts/voices/voices.json). Nếu thư mục hiện tại có file trùng tên thì file đó được ưu tiên.

**Xem danh sách giọng hiện có** (không cần PyTorch, chỉ cần `pip install donglaotts`):

```bash
donglaotts voices                                              # tất cả {{VOICE_COUNT}} giọng: id, tên, giới tính, ngôn ngữ, vùng miền
donglaotts voices --lang vi --gender female --region bac       # lọc: --lang vi|en  --gender female|male  --region bac|trung|nam
donglaotts voices --lang en                                    # các giọng tiếng Anh
donglaotts voices | grep -i khanh                              # tìm theo tên
```
```python
from donglaotts.voices import voices, audio_path

nam_bac = [v for v in voices() if v["lang"] == "vi" and v["gender"] == "male" and v["region"] == "bac"]
for v in nam_bac[:5]:
    print(v["id"], v["name"], v["desc"])        # dùng v["id"] làm giọng đọc
print(audio_path(nam_bac[0]["id"]))             # file MP3 nghe thử giọng đầu tiên
```
Trong giao diện web (`donglaotts serve`) có ô tìm kiếm, bộ lọc và nút ▶ nghe thử từng giọng; REST: `GET /api/library`.

**Dùng một giọng để đọc:**

```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}")
voice = DongLaoTTS.load_voice("bich-tinh")      # chỉ cần id; thay cho encode_voice(...)
tts.synthesize("Xin chào các bạn.", voice, seed=0).save("hello.wav")
```

{{presets_table}}
