---
language: [vi, en]
library_name: donglaotts
pipeline_tag: text-to-speech
license: mit
datasets: [DongLao/DongLaoAudio-Vi-5000h, DongLao/DongLaoAudio-Vi-En-2000h, nvidia/hifitts-2, vinai/PhoAudiobook, zeroweight-ai/ZeroSpeech]
tags: [tts, text-to-speech, vietnamese, english, voice-cloning, zero-shot, code-switching, onnx, cpu]
base_model: {{BASE}}
---
{{logo}}

{{langswitch}}

# DongLao-TTS v2 · ONNX

**Chạy trên CPU, không cần PyTorch** · student

{{partial:intro_v2}}
## Bắt đầu nhanh

```bash
pip install "donglaotts[onnx]"
```
```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx")
voice = tts.load_voice("bich-tinh")                    # built-in voice, or tts.encode_voice("my_voice.wav")
wav, info = tts.synthesize("Xin chào các bạn. Let's start the meeting at nine.", voice)
tts.save("hello.wav", wav)
```

{{partial:samples}}
## Tạo voice prompt

Dùng 3 đến 30 giây giọng nói sạch của một người đã đồng ý. 5 giây đầu (cắt ở chỗ ngắt) làm prompt; cả đoạn dùng để tính speaker embedding.

## API Python

```python
voice = tts.encode_voice("my_voice.wav")
tts.save_voice("my_voice.npy", voice)                  # later: tts.load_voice("my_voice.npy")
wav, info = tts.synthesize("Xin chào.", voice, seed=7)
```

{{partial:voices_v2}}
{{partial:output48k}}
{{partial:siblings_v2}}
{{partial:limits}}
{{partial:license_v2}}
{{partial:references}}
{{partial:citation_v2}}
