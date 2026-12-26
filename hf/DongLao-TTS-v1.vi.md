---
language: [vi, en]
library_name: donglaotts
pipeline_tag: text-to-speech
license: mit
datasets: [DongLao/DongLaoAudio-Vi-5000h, DongLao/DongLaoAudio-Vi-En-2000h]
tags: [tts, text-to-speech, vietnamese, english, voice-cloning, zero-shot, code-switching, pytorch]
---
{{logo}}

{{langswitch}}


# DongLao-TTS v1

**Tổng hợp tiếng nói tiếng Việt + tiếng Anh, clone giọng zero-shot** · Bản **PyTorch** (student + teacher)

{{partial:intro}}

## Bắt đầu nhanh

**1. Cài đặt** (Python 3.10 trở lên):
```bash
pip install "donglaotts[torch]"          # hoặc: uv pip install "donglaotts[torch]"
```
**2. Chạy** (copy nguyên đoạn này; đổi `giong_cua_toi.wav` thành file ghi âm của bạn, xem mục *Tạo voice prompt*):
```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}")        # tự tải trọng số lần đầu; dùng GPU nếu có
voice = tts.encode_voice("giong_cua_toi.wav")        # giọng mẫu của bạn
tts.synthesize("Xin chào các bạn. Let's start the meeting at nine.", voice, seed=0).save("hello.wav")
```
Xong: `hello.wav` là giọng nói 24 kHz. Muốn chất lượng cao nhất, thêm `variant="teacher"` vào `from_pretrained` (chậm hơn).

Không muốn viết Python? `donglaotts say "Xin chào các bạn" --voice giong_cua_toi.wav --out hello.wav --weights {{BASE}}`.
Giao diện web + REST API: `pip install "donglaotts[serve]"` rồi `donglaotts serve --weights {{BASE}}` (mở http://localhost:8000): chọn giọng có sẵn hoặc clone giọng (tải lên, ghi âm), chỉnh ngôn ngữ, tốc độ, cao độ, âm lượng, nghe và tải về.

{{partial:samples}}
{{partial:voiceprompt_pytorch}}
{{partial:voices_pytorch}}
{{partial:api_pytorch}}
{{partial:output48k}}
{{partial:pronunciation_pytorch}}
{{partial:siblings}}
{{partial:speed}}
{{partial:limits}}
{{partial:license}}
{{partial:references}}
{{partial:citation}}
