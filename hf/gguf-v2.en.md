---
language: [vi, en]
library_name: donglaotts
pipeline_tag: text-to-speech
license: mit
datasets: [DongLao/DongLaoAudio-Vi-5000h, DongLao/DongLaoAudio-Vi-En-2000h, nvidia/hifitts-2, vinai/PhoAudiobook, zeroweight-ai/ZeroSpeech]
tags: [tts, text-to-speech, vietnamese, english, voice-cloning, zero-shot, code-switching, gguf, ggml, cpu]
base_model: {{BASE}}
base_model_relation: quantized
---
{{logo}}

{{langswitch}}

# DongLao-TTS v2 · GGUF {{PRECISION}}

**Rust or C++ runtime on CPU** · student · {{SIZE}}

{{partial:intro_v2}}
## Quick start

```bash
pip install "donglaotts[rust]"          # donglaotts-rs 0.3.0 or newer
```
```python
from donglaotts_rs import RustTTS

tts = RustTTS.from_pretrained("{{BASE}}", precision="{{PRECISION}}")
tts.synthesize("Xin chào các bạn. Let's start the meeting at nine.", "bich-tinh").save("hello.wav")
```

{{partial:samples}}
## Create a voice prompt

Use 3 to 30 seconds of clean speech from one person who agreed to it. The first 5 s (ended at a pause) become the prompt; the whole clip gives the speaker embedding.

## Python API

```python
from donglaotts_rs import save_voice

voice = tts.clone_voice("my_voice.wav")                # downloads the encoders on first use
save_voice("my_voice.npy", voice)
tts.synthesize("Xin chào.", voice).save("me.wav")
```

{{partial:voices_v2}}
{{partial:output48k}}
{{partial:siblings_v2}}
{{partial:limits}}
{{partial:license_v2}}
{{partial:references}}
{{partial:citation_v2}}
