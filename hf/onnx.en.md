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

**Runs on CPU, no PyTorch needed** · student, with streaming and batch

{{partial:intro}}

## Quick start

**1. Install** (does not pull in PyTorch):
```bash
pip install "donglaotts[onnx]"
```
**2. Run** (copy this as is; replace `my_voice.wav` with your own recording, see *Create a voice prompt*):
```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx")       # downloads on first use; threads=4 sets the CPU threads
voice = tts.encode_voice("my_voice.wav")              # your reference voice
wav, info = tts.synthesize("Xin chào các bạn. Let's start the meeting at nine.", voice, seed=0)
tts.save("hello.wav", wav)
```
Done: `hello.wav` is 24 kHz speech.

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
