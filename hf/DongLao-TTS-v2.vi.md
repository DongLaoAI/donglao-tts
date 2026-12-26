---
language: [vi, en]
library_name: donglaotts
pipeline_tag: text-to-speech
license: mit
datasets: [DongLao/DongLaoAudio-Vi-5000h, DongLao/DongLaoAudio-Vi-En-2000h, nvidia/hifitts-2, vinai/PhoAudiobook, zeroweight-ai/ZeroSpeech]
tags: [tts, text-to-speech, vietnamese, english, voice-cloning, zero-shot, code-switching, pytorch]
---
{{logo}}

{{langswitch}}

# DongLao-TTS v2

**Chuyển văn bản thành giọng nói Việt + Anh, clone giọng zero-shot** · bản **PyTorch** (student + teacher)

{{partial:intro_v2}}
## Bắt đầu nhanh

```bash
pip install "donglaotts[torch]"
```
```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}")          # student; variant="teacher" for the teacher
voice = tts.load_voice("bich-tinh")                    # built-in voice, or tts.encode_voice("my_voice.wav")
tts.synthesize("Xin chào các bạn. Let's start the meeting at nine.", voice).save("hello.wav")
```

{{partial:samples}}
## Tạo voice prompt

Dùng 3 đến 30 giây giọng nói sạch của một người đã đồng ý. 5 giây đầu (cắt ở chỗ ngắt) làm prompt; cả đoạn dùng để tính speaker embedding.

## API Python

```python
voice = tts.encode_voice("my_voice.wav")
tts.save_voice("my_voice.npy", voice)                  # later: tts.load_voice("my_voice.npy")
tts.synthesize("Xin chào.", voice, seed=7).save("take2.wav")
for chunk in tts.stream("Xin chào các bạn.", voice):   # float32, 24 kHz
    pass
```

{{partial:voices_v2}}
{{partial:output48k}}
{{partial:siblings_v2}}
{{partial:limits}}
{{partial:license_v2}}
{{partial:references}}
{{partial:citation_v2}}
