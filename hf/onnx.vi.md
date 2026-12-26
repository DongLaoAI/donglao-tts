---
language: [vi, en]
library_name: donglaotts
pipeline_tag: text-to-speech
license: mit
datasets: [DongLao/DongLaoAudio-Vi-5000h, DongLao/DongLaoAudio-Vi-En-2000h]
tags: [tts, text-to-speech, vietnamese, english, voice-cloning, zero-shot, code-switching, onnx, cpu]
base_model: {{BASE}}
---
{{logo}}

{{langswitch}}


# DongLao-TTS v1 · ONNX

**Chạy trên CPU, không cần PyTorch** · student, có streaming và batch

{{partial:intro}}

## Bắt đầu nhanh

**1. Cài đặt** (không kéo theo PyTorch):
```bash
pip install "donglaotts[onnx]"
```
**2. Chạy** (copy nguyên đoạn này; đổi `giong_cua_toi.wav` thành file ghi âm của bạn, xem mục *Tạo voice prompt*):
```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx")       # tự tải lần đầu; threads=4 để chọn số luồng CPU
voice = tts.encode_voice("giong_cua_toi.wav")         # giọng mẫu của bạn
wav, info = tts.synthesize("Xin chào các bạn. Let's start the meeting at nine.", voice, seed=0)
tts.save("hello.wav", wav)
```
Xong: `hello.wav` là giọng nói 24 kHz.

{{partial:samples}}
{{partial:voiceprompt_onnx}}
{{partial:voices_onnx}}
{{partial:api_onnx}}
{{partial:output48k}}
{{partial:pronunciation_onnx}}
{{partial:siblings}}
{{partial:speed}}
{{partial:limits}}
{{partial:license}}
{{partial:references}}
{{partial:citation}}
