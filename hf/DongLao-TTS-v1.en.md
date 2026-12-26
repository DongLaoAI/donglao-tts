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

**Vietnamese + English text-to-speech with zero-shot voice cloning** · **PyTorch** build (student + teacher)

{{partial:intro}}

## Quick start

**1. Install** (Python 3.10 or newer):
```bash
pip install "donglaotts[torch]"          # or: uv pip install "donglaotts[torch]"
```
**2. Run** (copy this as is; replace `my_voice.wav` with your own recording, see *Create a voice prompt*):
```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}")        # downloads the weights on first use; uses the GPU if there is one
voice = tts.encode_voice("my_voice.wav")             # your reference voice
tts.synthesize("Xin chào các bạn. Let's start the meeting at nine.", voice, seed=0).save("hello.wav")
```
Done: `hello.wav` is 24 kHz speech. For the best quality add `variant="teacher"` to `from_pretrained` (slower).

Prefer no Python? `donglaotts say "Xin chào các bạn" --voice my_voice.wav --out hello.wav --weights {{BASE}}`.
Web UI + REST API: `pip install "donglaotts[serve]"` then `donglaotts serve --weights {{BASE}}` (open http://localhost:8000): pick a built-in voice or clone one (upload, record), set language, speed, pitch and volume, listen and download.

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
