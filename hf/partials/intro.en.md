## Introduction

**DongLao-TTS** reads text aloud in **anyone's voice** from a reference recording of about 5 seconds, without retraining.
It supports **Vietnamese, English and mixed Vietnamese-English sentences** (for example "Xin chào, let's start the meeting at nine").

- **Two models:** *student* (light, fast, the default) and *teacher* (best quality).
- **Runs anywhere:** GPU or CPU; builds that need no PyTorch (ONNX, C++/GGUF), with streaming.
- **Full source** (training, inference, REST API, web UI): https://github.com/DongLaoAI/donglao-tts
