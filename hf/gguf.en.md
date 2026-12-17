---
language: [vi, en]
library_name: donglaotts
pipeline_tag: text-to-speech
license: mit
datasets: [DongLao/DongLaoAudio-Vi-5000h, DongLao/DongLaoAudio-Vi-En-2000h]
tags: [tts, text-to-speech, vietnamese, english, voice-cloning, zero-shot, code-switching, gguf, ggml, cpu]
base_model: {{BASE}}
base_model_relation: quantized
---
{{logo}}

{{langswitch}}


# DongLao-TTS v1 · GGUF {{PRECISION}}

**C++ runtime on CPU, no Python needed at run time** · {{SIZE}} · {{PRECISION_NOTE_EN}}

{{partial:intro}}

## Quick start

**1. Build the C++ runtime once** (needs cmake and a C++17 compiler):
```bash
git clone https://github.com/DongLaoAI/donglao-tts && cd donglao-tts/cpp && tools/build.sh native && cd ../..
pip install "donglaotts[onnx]" huggingface_hub soundfile        # no PyTorch
```
**2. Run** (copy this as is; it downloads only this GGUF model and speaks with a built-in voice):
```python
import sys
import soundfile as sf
from huggingface_hub import snapshot_download
from donglaotts.voices import load_preset

sys.path.insert(0, "donglao-tts/cpp/tools")
from dtts_py import CppTTS

model = snapshot_download("{{BASE}}-{{PRECISION}}-gguf")                          # downloads the model on first use
voice = load_preset("hoang-nam")                                                  # built-in voice, ships with the donglaotts package
tts = CppTTS(f"{model}/student-{{PRECISION}}.gguf", lib="donglao-tts/cpp/build-native/libdtts_c.so", vocab=f"{model}/phonemes.json")
wav, info = tts.synthesize("Xin chào các bạn. Let's start the meeting at nine.", voice, seed=0)
sf.write("hello.wav", wav, tts.sample_rate)
```
Done: `hello.wav` is 24 kHz speech. Each format downloads only its own files: this run fetches no PyTorch and no ONNX or PyTorch model. To use your own voice, see *Create a voice prompt* (it fetches just three small encoder files).

{{partial:samples}}
{{partial:voiceprompt_gguf}}
{{partial:presets_gguf}}
{{partial:api_gguf}}
{{partial:pronunciation_gguf}}
{{partial:siblings}}
{{partial:speed}}
{{partial:limits}}
{{partial:license}}
{{partial:references}}
{{partial:citation}}
