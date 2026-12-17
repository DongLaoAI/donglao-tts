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

**Runtime C++ trên CPU, không cần Python khi chạy** · {{SIZE}} · {{PRECISION_NOTE_VI}}

{{partial:intro}}

## Bắt đầu nhanh

**1. Biên dịch runtime C++ một lần** (cần cmake và trình biên dịch C++17):
```bash
git clone https://github.com/DongLaoAI/donglao-tts && cd donglao-tts/cpp && tools/build.sh native && cd ../..
pip install "donglaotts[onnx]" huggingface_hub soundfile        # không cài PyTorch
```
**2. Chạy** (copy nguyên đoạn này; chỉ tải model GGUF này, giọng đọc dùng giọng có sẵn):
```python
import sys
import soundfile as sf
from huggingface_hub import snapshot_download
from donglaotts.voices import load_preset

sys.path.insert(0, "donglao-tts/cpp/tools")
from dtts_py import CppTTS

model = snapshot_download("{{BASE}}-{{PRECISION}}-gguf")                          # tự tải model lần đầu
voice = load_preset("hoang-nam")                                                  # giọng có sẵn, đi kèm gói donglaotts
tts = CppTTS(f"{model}/student-{{PRECISION}}.gguf", lib="donglao-tts/cpp/build-native/libdtts_c.so", vocab=f"{model}/phonemes.json")
wav, info = tts.synthesize("Xin chào các bạn. Let's start the meeting at nine.", voice, seed=0)
sf.write("hello.wav", wav, tts.sample_rate)
```
Xong: `hello.wav` là giọng nói 24 kHz. Mỗi định dạng chỉ tải đúng file của nó: lần chạy này không tải PyTorch và không tải model ONNX hay PyTorch. Muốn dùng giọng của chính bạn, xem mục *Tạo voice prompt* (tải thêm đúng 3 file encoder nhỏ).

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
