## Introduction

**DongLao-TTS** reads text aloud in **anyone's voice** from a reference recording of about 5 seconds, without retraining.
It supports **Vietnamese, English and mixed Vietnamese-English sentences** (for example "Xin chào, let's start the meeting at nine").

- **Fast and light on a plain CPU:** the student has only **28.6M parameters**; the ONNX/GGUF builds deliver a **TTFA (time to first audio) under 50 ms** when streaming, run **about 18–28 times faster than real time** on 4 CPU threads and use **87–178 MiB of RAM (GGUF)** or about **430 MiB (ONNX)**, no GPU needed (numbers and conditions: section [Speed](#speed)).
- **Two models:** *student* (light, fast, the default) and *teacher* (best quality).
- **Runs anywhere:** GPU or CPU; builds that need no PyTorch (ONNX, C++/GGUF), with streaming.
- **Optional 48 kHz:** the default output is 24 kHz; turn on DongLao-AudioSR (CPU) to get 48 kHz audio.
- **Full source** (training, inference, REST API, web UI): https://github.com/DongLaoAI/donglao-tts
