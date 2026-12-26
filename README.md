<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg">
    <img src="assets/logo.svg" width="480" alt="DongLao-TTS">
  </picture>
</p>

# DongLao-TTS: Vietnamese-English Text-to-Speech with Zero-Shot Voice Cloning

**DongLao-TTS** is an open-source, lightweight, on-device text-to-speech (TTS) model for **Vietnamese and English**,
with **zero-shot voice cloning** and **Vietnamese-English code-switching** ("Xin chào, let's start the meeting at nine").
Give it a reference clip of about 5 seconds and a text; get speech in that voice, with no retraining.

It is designed for **low-latency CPU inference**: real-time streaming and offline speech synthesis, with no GPU and no PyTorch needed.
The 28.6M-parameter student model runs with PyTorch, ONNX Runtime, or GGUF through a small C++ runtime.

> **Benchmark** (AMD Threadripper 9960X, 4 CPU threads, one sentence at a time): the GGUF q8_0 build reaches a
> **time to first audio (TTFA) of 19 ms**, a real-time factor (RTF) of **0.036** (27.6 times faster than real time) and uses **87 MiB of RAM**;
> the model file is 60 MiB. The ONNX build: 34 ms TTFA, 18.2 times faster than real time, 434 MiB of RAM.
> Conditions, definitions and the command to reproduce: [Performance benchmarks](#performance-benchmarks).

[![CI](https://github.com/DongLaoAI/donglao-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/DongLaoAI/donglao-tts/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/donglaotts?logo=pypi&logoColor=white&cacheSeconds=3600)](https://pypi.org/project/donglaotts/) [![Python](https://img.shields.io/pypi/pyversions/donglaotts?logo=python&logoColor=white&cacheSeconds=3600)](https://pypi.org/project/donglaotts/) [![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE) [![GitHub](https://img.shields.io/badge/GitHub-donglao--tts-181717?logo=github&logoColor=white)](https://github.com/DongLaoAI/donglao-tts)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DongLaoAI/donglao-tts/blob/main/examples/quickstart.ipynb) [![Hugging Face PyTorch](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-PyTorch-orange)](https://huggingface.co/DongLao/DongLao-TTS-v1) [![Hugging Face ONNX](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ONNX-blue)](https://huggingface.co/DongLao/DongLao-TTS-v1-onnx) [![Hugging Face GGUF%20f16](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-GGUF%20f16-brightgreen)](https://huggingface.co/DongLao/DongLao-TTS-v1-f16-gguf) [![Hugging Face GGUF%20q8__0](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-GGUF%20q8__0-yellowgreen)](https://huggingface.co/DongLao/DongLao-TTS-v1-q8_0-gguf) [![Hugging Face v2](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-v2-orange)](https://huggingface.co/DongLao/DongLao-TTS-v2)

**English** | [Tiếng Việt](README.vi.md) · [Docs](docs/README.md) · [Weights v1](https://huggingface.co/DongLao/DongLao-TTS-v1) · [Weights v2](https://huggingface.co/DongLao/DongLao-TTS-v2)

- **Zero-shot voice cloning** from about 5 s of reference audio, or one of the 655 built-in voices.
- **Vietnamese, English and code-switching** in the same sentence.
- **CPU-first and offline:** ONNX and GGUF builds need no PyTorch and no GPU; after the weights are downloaded nothing leaves your machine.
- **Real-time streaming** (first audio after one 80 ms frame) and batch synthesis.
- **Three runtimes:** PyTorch (GPU or CPU), ONNX Runtime, and GGUF (f32 / f16 / q8_0) through a C++ runtime.
- **Two models:** `student` (6 layers, 28.6M parameters, fast, default) and `teacher` (24 layers, 85.2M parameters, best quality).
- **Every way to use it:** one-line CLI, Python API, REST API (with an OpenAI-compatible `/v1/audio/speech` endpoint) and a web UI.
- **Reproducible:** full training recipes for teacher and student, plus the data pipeline (align → pack → phonemize).

> v2 (v1 plus a speaker embedding) is in the code; its weights are not published yet: [docs/V2.md](docs/V2.md).
>
> v2 repositories on Hugging Face (they open once the weights are published): [PyTorch](https://huggingface.co/DongLao/DongLao-TTS-v2) · [ONNX](https://huggingface.co/DongLao/DongLao-TTS-v2-onnx) · [GGUF f32](https://huggingface.co/DongLao/DongLao-TTS-v2-f32-gguf) · [f16](https://huggingface.co/DongLao/DongLao-TTS-v2-f16-gguf) · [q8_0](https://huggingface.co/DongLao/DongLao-TTS-v2-q8_0-gguf).
>
> v1 = first public release. Weights are published separately on Hugging Face (see [docs/RELEASE.md](docs/RELEASE.md)).

## Contents

- [Model specifications](#model-specifications)
- [Performance benchmarks](#performance-benchmarks)
  - [How it was measured](#how-it-was-measured)
  - [One sentence](#one-sentence)
  - [Many sentences at once](#many-sentences-at-once)
- [Audio demos](#audio-demos)
- [Install](#install)
- [Quick start](#quick-start)
  - [Command line](#command-line)
  - [Python](#python)
    - [A. PyTorch (GPU or CPU)](#a-pytorch-gpu-or-cpu)
    - [B. ONNX (CPU only, no PyTorch)](#b-onnx-cpu-only-no-pytorch)
    - [C. GGUF (C++ runtime, the lightest)](#c-gguf-c-runtime-the-lightest)
  - [Built-in voices (no recording needed)](#built-in-voices-no-recording-needed)
  - [Python: streaming, batch, batch + streaming](#python-streaming-batch-batch--streaming)
  - [Fix pronunciation (JSON dictionary, applied on every run)](#fix-pronunciation-json-dictionary-applied-on-every-run)
  - [Web UI and REST API](#web-ui-and-rest-api)
  - [Change the port and address](#change-the-port-and-address)
- [Formats](#formats)
- [Use cases](#use-cases)
- [Training datasets](#training-datasets)
- [Architecture](#architecture)
- [Train your own](#train-your-own)
- [FAQ](#faq)
- [Documentation](#documentation)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [References and acknowledgements](#references-and-acknowledgements)
- [Citation](#citation)
- [License](#license)

<p align="center"><img src="assets/screenshots/ui-dark-tts-en.png" alt="DongLao Studio web UI (dark mode): text to speech" width="900"></p>

<p align="center"><em>DongLao-TTS user interface</em></p>

## Model specifications

| Specification | DongLao-TTS |
|---|---|
| Task | Text-to-speech, zero-shot voice cloning |
| Languages | Vietnamese, English (Vietnamese-English code-switching in one sentence) |
| Student model | 6 layers, 28.6M parameters (language-model backbone); about 40M parameters with the 11.5M-parameter codec decoder that the ONNX and GGUF files also contain |
| Teacher model | 24 layers, 85.2M parameters (best quality; PyTorch only) |
| Representation | 64-d continuous latents at 12.5 Hz, causal transformer + flow-matching head, phoneme input ([sea-g2p](https://github.com/pnnbao97/sea-g2p)) |
| Voice encoder | frozen codec encoder (82M parameters), used only to clone a voice from a recording; the built-in voices need none |
| Reference audio | about 5 s (a clean 3-10 s recording; up to 5 s are used, ended at a pause) |
| Audio output | 24 kHz mono |
| Inference | CPU or GPU (PyTorch); CPU (ONNX Runtime, GGUF) |
| Backends | PyTorch, ONNX, GGUF (C++ runtime, ggml) |
| Quantization | GGUF f32 (152 MiB), f16 (77 MiB), q8_0 (60 MiB) |
| Streaming | supported (PyTorch, ONNX, GGUF) |
| Batch inference | supported (PyTorch, ONNX) |
| Offline use | yes, once the weights are downloaded (`donglaotts download`) |
| Interfaces | Python API, CLI, REST API (+ OpenAI-compatible endpoint), web UI |
| Python package | [`donglaotts`](https://pypi.org/project/donglaotts/) (no hyphen), Python ≥ 3.10 |
| Training data | DongLaoAudio-Vi-5000h, DongLaoAudio-Vi-En-2000h, HiFiTTS-2 ([details](#training-datasets)) |
| License | MIT (code and weights) |

<a id="speed"></a>
## Performance benchmarks

Measured on an AMD Threadripper 9960X CPU (4 threads) and an NVIDIA RTX 5090 GPU, with `scripts/bench.py`
(raw results in [docs/bench/](docs/bench/)). These are the project's own measurements; run the script on your hardware to compare.

### How it was measured

- **Statistic:** the **median** over the test sentences (20 by default, `--n`; about 5 s of speech each), after one warm-up synthesis, so the numbers are
  **warm-start** (loading the model is not included). Batch rows: median of 3 repetitions (`--reps`). Run it on an otherwise idle machine: the numbers move by about ±15 % when the CPU or GPU is shared.
- **Definitions:** *RTF* = processing time / audio duration (lower is better); *Times faster* = 1 / RTF; *TTFA* = time from the call until the first audio piece
  (one codec frame, 80 ms of audio) is ready when streaming.
- **What is timed:** the voice is given as a pre-encoded latent file (`voice.npy`), so **voice encoding is not included**, and neither is the 312 MiB ONNX voice encoder in the RAM
  figures (cloning a new voice from a recording loads it). PyTorch and ONNX timings start from **text** (the sea-g2p text front end is included); the GGUF timings start from
  **phonemes** (the front end ran beforehand).
- **RAM / VRAM:** resident memory of the process that runs the model, and peak GPU memory.
- **Not recorded in the result files:** operating system and library versions. Report them together with your numbers when you compare.

Reproduce:

```bash
python scripts/bench.py --weights weights/v1 --voice voice.npy --texts texts.txt \
    --pytorch cuda,cpu --onnx --gguf cpp/build-native/dtts_cli --threads 4 --out bench.json
```

`voice.npy` is a pre-encoded voice `[frames, 64]`, `texts.txt` has one sentence per line.


### One sentence

| How you run it | Sentence ready in | Times faster | RTF | TTFA | RAM | VRAM |
|---|---|---|---|---|---|---|
| GPU RTX 5090, PyTorch, student | 224 ms | 19.4 | 0.052 | 10 ms | 1.8 GiB | 0.64 GiB |
| GPU RTX 5090, PyTorch, teacher | 1.13 s | 3.6 | 0.279 | 26 ms | 1.8 GiB | 0.91 GiB |
| CPU, PyTorch, student | 591 ms | 7.6 | 0.132 | 38 ms | 2.3 GiB | - |
| CPU, ONNX | 240 ms | 18.2 | 0.055 | 34 ms | 434 MiB | - |
| CPU, GGUF f32 | 194 ms | 23.1 | 0.043 | 28 ms | 178 MiB | - |
| CPU, GGUF f16 | 189 ms | 23.2 | 0.043 | 26 ms | 104 MiB | - |
| CPU, GGUF q8_0 | 161 ms | 27.6 | 0.036 | 19 ms | 87 MiB | - |

### Many sentences at once

Bulk work (a busy server, building datasets, audiobooks). Sentences per second are for 4.4 s sentences.

| How you run it | Sentences per batch | Time for the batch | Sentences per second | Times faster | RAM | VRAM |
|---|---|---|---|---|---|---|
| GPU RTX 5090, PyTorch | 8 | 334 ms | 24.0 | 126 | 1.8 GiB | 0.61 GiB |
| | 32 | 475 ms | 67.4 | 288 | 1.8 GiB | 0.95 GiB |
| | 128 | 746 ms | 171.5 | 731 | 1.9 GiB | 2.29 GiB |
| CPU, ONNX, 4 threads | 4 | 588 ms | 6.8 | 31 | 906 MiB | - |
| | 32 | 3.62 s | 8.8 | 38 | 1.3 GiB | - |
| CPU, GGUF q8_0, 4 processes in parallel | 4 | 6.9 s for 353 s of audio | about 11.7 | 51 | about 0.35 GiB | - |

**Rule of thumb:** a GPU and many sentences → PyTorch on GPU. One sentence at a time, no GPU, or you want to hear it right away → GGUF or ONNX.

<details>
<summary>More numbers per batch size</summary>

| PyTorch GPU student, batch | 1 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|
| Time / sentence | 186 ms | 66.7 ms | 41.7 ms | 23.4 ms | 14.8 ms | 8.8 ms | 5.8 ms |
| Peak VRAM | 0.55 GiB | 0.59 GiB | 0.61 GiB | 0.73 GiB | 0.95 GiB | 1.40 GiB | 2.29 GiB |

| ONNX CPU, batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Time / sentence | 395 ms | 264 ms | 147 ms | 148 ms | 126 ms | 113 ms | 113 ms |
| RAM | 722 MiB | 793 MiB | 906 MiB | 1.0 GiB | 1.1 GiB | 1.3 GiB | 1.8 GiB |

</details>

## Audio demos

Samples (a reference voice from the training sets and the speech cloned from it, in Vietnamese, English and mixed Vietnamese-English, plus the quality of f16 / q8_0)
play directly on the Hugging Face model cards: [PyTorch](https://huggingface.co/DongLao/DongLao-TTS-v1) · [ONNX](https://huggingface.co/DongLao/DongLao-TTS-v1-onnx) ·
[GGUF f16](https://huggingface.co/DongLao/DongLao-TTS-v1-f16-gguf) · [GGUF q8_0](https://huggingface.co/DongLao/DongLao-TTS-v1-q8_0-gguf).
To hear it on your machine: `donglaotts say "Xin chào các bạn, let's test the meeting at nine." --voice bich-tinh --out hello.wav` (see [Quick start](#quick-start)).

## Install

```bash
# PyTorch inference (student + teacher); or: uv pip install "donglaotts[torch]"
pip install "donglaotts[torch]"
# CPU only, NO PyTorch (ONNX runtime, about 220 MB installed)
pip install "donglaotts[onnx]"
pip install "donglaotts[rust]"    # Rust runtime on the CPU (GGUF), no PyTorch
pip install "donglaotts[serve]"   # web UI + REST API (includes PyTorch + ONNX Runtime)
pip install "donglaotts[all]"     # everything: torch, onnx, serve, export, data tools
uvx --from "donglaotts[serve]" donglaotts serve    # run without installing (uv)
uv add "donglaotts[torch]"                          # add to a uv project
# latest from git
pip install "donglaotts[torch] @ git+https://github.com/DongLaoAI/donglao-tts"
```

Python ≥ 3.10. The core package is very light: just numpy, soundfile and sea-g2p (phonemes, CLI, weight download, C++ wrapper); the model runtime is an extra.
Installing an extra never upgrades a PyTorch you already have (it only needs to be ≥ 2.5):

| Extra | Adds | Use it for |
|---|---|---|
| `torch` | PyTorch, safetensors, pydantic, pyyaml | `DongLaoTTS` (GPU or CPU), student and teacher |
| `onnx` | onnxruntime | `OnnxTTS`, CPU, no PyTorch |
| `serve` | `torch` + FastAPI, uvicorn, `onnxruntime` | `donglaotts serve` |
| `export` | `torch` + typer, onnx | `donglaotts export`, `export-onnx` |
| `data` | `torch` + typer, transformers, torchaudio, scipy, sphn | `donglaotts align / pack / phonemize`, training data |
| `dev` | `all` + pytest, ruff | contributing |

A GPU is recommended for PyTorch; the student also runs on CPU. For CPU-only deployment use the ONNX or GGUF builds (see [Formats](#formats)).

## Quick start

Weights are **downloaded from Hugging Face** on first use and cached. Every format is its own repository, so you only download the one you run:

| Format | Install | Repo downloaded | Use it when |
|---|---|---|---|
| PyTorch | `pip install "donglaotts[torch]"` | `DongLao/DongLao-TTS-v1` | you have a GPU or want the best quality (student and teacher) |
| ONNX | `pip install "donglaotts[onnx]"` | `DongLao/DongLao-TTS-v1-onnx` | CPU only, no PyTorch wanted |
| GGUF | `pip install "donglaotts[onnx]"` + build the C++ runtime | `DongLao/DongLao-TTS-v1-f16-gguf` (or `q8_0`, `f32`) | lightest, C++ runtime |
| GGUF (Rust) | `pip install "donglaotts[rust]"` | `DongLao/DongLao-TTS-v1-f16-gguf` (or `q8_0`, `f32`) | CPU only, no PyTorch and nothing to compile |

### Command line

```bash
donglaotts say "Xin chào các bạn, hôm nay trời đẹp quá. Let's test the meeting at nine." \
    --voice bich-tinh --weights DongLao/DongLao-TTS-v1 --out hello.wav
# ONNX, no PyTorch
donglaotts say "Xin chào các bạn." --voice bich-tinh \
    --weights DongLao/DongLao-TTS-v1-onnx --out hello.wav
```

`--voice` is the id of a built-in voice (for example `bich-tinh`, see [Built-in voices](#built-in-voices-no-recording-needed)) or your own clean 3–10 s clip
(up to 5 s are used, ended at a pause). Add `--variant teacher` for the best quality (PyTorch, see below for downloading the teacher).

To download ahead and run offline:

```bash
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch,onnx          # student only
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch --variants student,teacher   # add the teacher
donglaotts say "Xin chào." --voice bich-tinh --weights weights/v1 --out a.wav                    # PyTorch
donglaotts say "Xin chào." --voice bich-tinh --weights weights/v1 --backend onnx --out a.wav     # ONNX
```

Only the student is downloaded by default; `--variant teacher` needs the teacher downloaded as above. The ONNX build only has the student. GGUF is used from Python (see below).

### Python

Each format below has **two examples that run as they are**, copy the whole block:
- **Built-in voice:** uses the voice `bich-tinh` (full list in [Built-in voices](#built-in-voices-no-recording-needed)).
- **Your own voice (voice cloning):** clones a voice from a clean recording (wav/flac/ogg) of 3–10 s; the model uses at most 5 s, cut at a pause.

Pick one format. Weights download themselves from Hugging Face the first time.

#### A. PyTorch (GPU or CPU)

*Built-in voice:*

```python
from donglaotts import DongLaoTTS

# 1. Load the model. For the best quality add: variant="teacher"
tts = DongLaoTTS.from_pretrained("DongLao/DongLao-TTS-v1")

# 2. Pick a built-in voice.
voice = DongLaoTTS.load_voice("bich-tinh")

# 3. Generate speech. The same seed gives the same result.
out = tts.synthesize("Xin chào, đây là DongLao-TTS.", voice, seed=0)

# 4. Save it. (out.audio is a numpy array, out.sample_rate = 24000)
out.save("hello.wav")
```

*Your own voice (voice cloning):*

```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("DongLao/DongLao-TTS-v1")

# 1. Encode the voice from your recording.
voice = tts.encode_voice("my_voice.wav")

# 2. (Optional) Save it so you do not have to encode it again.
tts.save_voice("me.npy", voice)
# next time: voice = DongLaoTTS.load_voice("me.npy")

# 3. Read with your voice.
tts.synthesize("Xin chào, đây là giọng của tôi.", voice, seed=0).save("clone.wav")
```

#### B. ONNX (CPU only, no PyTorch)

*Built-in voice:*

```python
from donglaotts.onnx import OnnxTTS

# 1. Load the model. It downloads itself the first time (464 MiB).
tts = OnnxTTS.from_pretrained("DongLao/DongLao-TTS-v1-onnx")

# 2. Pick a built-in voice.
voice = OnnxTTS.load_voice("bich-tinh")

# 3. Generate speech. Long text is split into sentences. The result is a float32 numpy array, 24 kHz.
wav = tts.synthesize_long("Xin chào, đây là DongLao-TTS.", voice, seed=0)

# 4. Save it.
tts.save("hello.wav", wav)
```

*Your own voice (voice cloning):*

```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("DongLao/DongLao-TTS-v1-onnx")

# 1. Encode the voice from your recording.
voice = tts.encode_voice("my_voice.wav")

# 2. (Optional) Save it so you do not have to encode it again.
OnnxTTS.save_voice("me.npy", voice)
# next time: voice = OnnxTTS.load_voice("me.npy")

# 3. Read with your voice.
wav = tts.synthesize_long("Xin chào, đây là giọng của tôi.", voice, seed=0)
tts.save("clone.wav", wav)
```

#### C. GGUF (C++ runtime, the lightest)

Build the C++ runtime once (needs cmake and a C++17 compiler). The GGUF build has no voice encoder of its own, so voice cloning uses the 3 small encoder files of the ONNX repo (about 312 MiB, no PyTorch needed) through `pip install "donglaotts[onnx]"`:

```bash
git clone https://github.com/DongLaoAI/donglao-tts
cd donglao-tts/cpp && tools/build.sh native && cd ../..
pip install "donglaotts[onnx]"
```

*Built-in voice:*

```python
import sys

import soundfile as sf
from donglaotts.hub import snapshot_download
from donglaotts.voices import load_builtin

# 1. Download the GGUF model (77 MiB; the smaller q8_0 build is 60 MiB). Later runs use the cache.
model = snapshot_download("DongLao/DongLao-TTS-v1-f16-gguf")

# 2. Load it with the C++ wrapper from the repository you just cloned.
sys.path.insert(0, "donglao-tts/cpp/tools")
from dtts_py import CppTTS

tts = CppTTS(
    f"{model}/student-f16.gguf",
    lib="donglao-tts/cpp/build-native/libdtts_c.so",
    vocab=f"{model}/phonemes.json",
)

# 3. Generate speech with a built-in voice. Returns (audio array, info).
wav, info = tts.synthesize("Xin chào, đây là DongLao-TTS.", load_builtin("bich-tinh"), seed=0)

# 4. Save it.
sf.write("hello.wav", wav, tts.sample_rate)
```

*Your own voice (voice cloning):*

```python
import sys

import numpy as np
import soundfile as sf
from donglaotts.hub import snapshot_download
from donglaotts.onnx import VoiceEncoder

# 1. Load the GGUF model (as in the example above).
model = snapshot_download("DongLao/DongLao-TTS-v1-f16-gguf")
sys.path.insert(0, "donglao-tts/cpp/tools")
from dtts_py import CppTTS

tts = CppTTS(
    f"{model}/student-f16.gguf",
    lib="donglao-tts/cpp/build-native/libdtts_c.so",
    vocab=f"{model}/phonemes.json",
)

# 2. Encode the voice from your recording with the ONNX encoder (downloads only 3 small files, no PyTorch).
encoder = VoiceEncoder.from_pretrained("DongLao/DongLao-TTS-v1-onnx")
voice = encoder.encode("my_voice.wav")

# 3. (Optional) Save it so you do not have to encode it again: np.save("me.npy", voice), then voice = np.load("me.npy")
np.save("me.npy", voice)

# 4. Read with your voice.
wav, info = tts.synthesize("Xin chào, đây là giọng của tôi.", voice, seed=0)
sf.write("clone.wav", wav, tts.sample_rate)
```

#### D. GGUF (Rust runtime, nothing to compile)

The same GGUF files from a ready-made wheel, with voice cloning and streaming. Details: [rust/python/README.md](rust/python/README.md).

```bash
pip install "donglaotts[rust]"      # the same as: pip install donglaotts-rs
```

```python
from donglaotts_rs import RustTTS, save_voice

tts = RustTTS.from_pretrained()     # the f16 model (77 MiB), downloaded once

# Built-in voice
tts.synthesize("Xin chào, đây là DongLao-TTS.", "bich-tinh", seed=0).save("hello.wav")

# Your own voice: the first call downloads the codec (374 MB)
voice = tts.clone_voice("my_voice.wav")
save_voice("me.npy", voice)         # next time: pass "me.npy" as the voice
tts.synthesize("Xin chào, đây là giọng của tôi.", voice, seed=0).save("clone.wav")
```

Per-format details: [Formats](#formats) and [docs/FORMATS.md](docs/FORMATS.md).

### Built-in voices (no recording needed)

**655 synthetic voices** (not real people) ship with the package: Vietnamese (female and male; Northern, Central and Southern accents) and English. Pass the voice **`id`** (for example `bich-tinh`): no prefix, no file. A file with that name in the current folder takes priority over the id.

| Language | Gender | Region | Voices | Example ids |
|---|---|---|---|---|
| Vietnamese | Female | North | 170 | `anh-tram`, `binh-ngoc`, `bich-dung` |
| Vietnamese | Female | Central | 5 | `ha-ly`, `mi-may`, `nghi-khoi` |
| Vietnamese | Female | South | 77 | `an-duyen`, `an-nhan`, `an-van` |
| Vietnamese | Female | not labelled | 59 | `binh-thao`, `bach-cuc`, `bao-ly` |
| Vietnamese | Male | North | 164 | `an-hoang`, `an-dat`, `anh-hien` |
| Vietnamese | Male | Central | 7 | `chi-uy`, `dan-nhuan`, `khoi-vi` |
| Vietnamese | Male | South | 87 | `anh-trung`, `bach-dung`, `binh-hau` |
| Vietnamese | Male | not labelled | 42 | `bach-tuong`, `binh-luc`, `bao-nhat` |
| English | Female | - | 15 | `bella-irwin`, `ella-fischer`, `fiona-palmer` |
| English | Male | - | 29 | `caleb-chase`, `declan-dawson`, `dylan-harper` |

```bash
donglaotts voices                                   # list: id, name, gender, language, region (655 rows)
donglaotts voices --lang vi --gender female --region bac     # filter: --lang vi|en  --gender female|male  --region bac|trung|nam
donglaotts say "Xin chào các bạn." --voice bich-tinh --out hello.wav
```
```python
# `tts` is the model loaded in the Python section above.
# List the built-in voices (id, name, gender, lang, region, desc):
from donglaotts.voices import voices
print([v["id"] for v in voices() if v["lang"] == "vi" and v["gender"] == "male"][:5])

# Use one by its id (OnnxTTS.load_voice works the same way):
voice = DongLaoTTS.load_voice("bich-tinh")
tts.synthesize("Xin chào các bạn.", voice, seed=0).save("hello.wav")
```
The web UI lists them with search, filters (gender, region, language) and a ▶ preview of each voice; the full list is in [voices.json](src/donglaotts/voices/voices.json).

### Python: streaming, batch, batch + streaming

Three ways to read, from one sentence to many. The examples use the `tts` and `voice` created in the Python section above (PyTorch or ONNX).

**Streaming: hear the audio as soon as the first piece exists**, without waiting for the whole sentence.

```python
pieces = []
for piece in tts.stream("Nghe ngay khi vừa có âm thanh.", voice, seed=0):
    # Each piece is a short chunk of audio (float32 array, 24 kHz).
    # Feed it to your player here; this example just collects it.
    pieces.append(piece)
```

**Batch: many sentences in one go** (highest throughput, especially on a GPU).

```python
outs = tts.synthesize_batch(["Câu thứ nhất.", "Câu thứ hai."], voice, seed=0)

# The result is a list, in the order of the sentences.
outs[0].save("a.wav")
outs[1].save("b.wav")
```

**Batch + streaming: many sentences at once, each one returned as soon as its audio exists.**

```python
texts = ["Vâng.", "Hôm nay trời đẹp, chúng ta cùng đi dạo nhé."]
audio = {i: [] for i in range(len(texts))}   # collect the pieces of each sentence

for i, piece, last in tts.stream_batch(texts, voice, seed=0):
    # i: which sentence this is.  last: True when sentence i has been read completely.
    audio[i].append(piece)
```

Short texts finish early and are returned at once; they do not wait for the longest text of the batch. `OnnxTTS` has the same three calls
(`stream`, `synthesize_batch`, `stream_batch`; see the [ONNX model card](https://huggingface.co/DongLao/DongLao-TTS-v1-onnx) and [docs/FORMATS.md](docs/FORMATS.md)).
Measured latencies and throughput: [docs/bench/bench_stream_batch.json](docs/bench/bench_stream_batch.json).

### Fix pronunciation (JSON dictionary, applied on every run)

Text is turned into phonemes by [sea-g2p](https://github.com/pnnbao97/sea-g2p). When a word is read wrongly (an abbreviation, a name, a foreign word), write the right reading into a JSON file; it is applied on **every run** (Python, command line, server, web UI) without changing any code.

**Step 1. Create `lexicon.json`** in the folder you run from (or point to another file with the `DONGLAOTTS_LEXICON` environment variable, or the `--lexicon` option of `say` and `serve`):

```json
{
  "zalo": "da lô",
  "signal": "sig nal",
  "OTP": "/ˈoʊ tˈiː pˈiː/"
}
```

- A value **without slashes** is replacement text: `zalo` is read like `da lô` (numbers and English words in it are still normalised as usual). This is the easy way, try it first.
- A value **between two slashes** is the phoneme string used for exactly that word. Use it when respelling does not give the sound you want.
- A key is a word or phrase, matched as whole words, ignoring case. An edit to the file applies to the next sentence, no restart needed.

**Step 2. Listen to it, then adjust.** `donglaotts phonemes` prints how the model will read the text (the dictionary included):

```bash
donglaotts phonemes "Mã OTP của bạn là 123456, vui lòng tải ứng dụng Zalo."
# mˈaː5 ˈo t̪ˈe fˈe kˌuə4 ... zˈɑːloʊ.        <- without the dictionary: "OTP" is spelled letter by letter, "Zalo" is English
# mˈaː5 ˈoʊ tˈiː pˈiː kˌuə4 ... zˈaː lˈo.     <- with the dictionary
```

To get the phonemes of another reading to paste between the slashes, let sea-g2p read another spelling of the same word: `donglaotts phonemes "oh tee pee" --lang en` gives `ˈoʊ tˈiː pˈiː`, `donglaotts phonemes "da lô"` gives `zˈaː lˈo`.

**Step 3. Use it in code.** Each example below runs as it is: it creates `lexicon.json`, reads the same sentence **without** and **with** the dictionary, and saves `before.wav` and `after.wav` so you can compare them by ear (same `seed`, so the difference comes only from the dictionary).

*PyTorch:*

```python
import json

from donglaotts import DongLaoTTS, set_lexicon

TEXT = "Your OTP is 123456, please download the Zalo app."

# 1. Create the dictionary (or write lexicon.json by hand in any editor).
with open("lexicon.json", "w", encoding="utf-8") as f:
    json.dump({"zalo": "da lô", "OTP": "/ˈoʊ tˈiː pˈiː/"}, f, ensure_ascii=False, indent=2)

# 2. Load the model and a voice.
tts = DongLaoTTS.from_pretrained("DongLao/DongLao-TTS-v1")
voice = DongLaoTTS.load_voice("bich-tinh")

# 3. Without the dictionary (set_lexicon({}) turns it off).
set_lexicon({})
tts.synthesize(TEXT, voice, seed=0).save("before.wav")

# 4. With the dictionary. Same seed: only the reading of "OTP" and "Zalo" changes.
set_lexicon("lexicon.json")
tts.synthesize(TEXT, voice, seed=0).save("after.wav")
```

*ONNX:*

```python
import json

from donglaotts import set_lexicon
from donglaotts.onnx import OnnxTTS

TEXT = "Your OTP is 123456, please download the Zalo app."

# 1. Create the dictionary.
with open("lexicon.json", "w", encoding="utf-8") as f:
    json.dump({"zalo": "da lô", "OTP": "/ˈoʊ tˈiː pˈiː/"}, f, ensure_ascii=False, indent=2)

# 2. Load the model and a voice.
tts = OnnxTTS.from_pretrained("DongLao/DongLao-TTS-v1-onnx")
voice = OnnxTTS.load_voice("bich-tinh")

# 3. Without the dictionary.
set_lexicon({})
tts.save("before.wav", tts.synthesize_long(TEXT, voice, seed=0))

# 4. With the dictionary.
set_lexicon("lexicon.json")
tts.save("after.wav", tts.synthesize_long(TEXT, voice, seed=0))
```

*GGUF* (needs the C++ runtime built as in section C above):

```python
import json
import sys

import soundfile as sf
from donglaotts import set_lexicon
from donglaotts.hub import snapshot_download
from donglaotts.voices import load_builtin

TEXT = "Your OTP is 123456, please download the Zalo app."

# 1. Create the dictionary.
with open("lexicon.json", "w", encoding="utf-8") as f:
    json.dump({"zalo": "da lô", "OTP": "/ˈoʊ tˈiː pˈiː/"}, f, ensure_ascii=False, indent=2)

# 2. Load the GGUF model and a voice (as in example C above).
model = snapshot_download("DongLao/DongLao-TTS-v1-f16-gguf")
sys.path.insert(0, "donglao-tts/cpp/tools")
from dtts_py import CppTTS

tts = CppTTS(
    f"{model}/student-f16.gguf",
    lib="donglao-tts/cpp/build-native/libdtts_c.so",
    vocab=f"{model}/phonemes.json",
)
voice = load_builtin("bich-tinh")

# 3. Without the dictionary.
set_lexicon({})
wav, _ = tts.synthesize(TEXT, voice, seed=0)
sf.write("before.wav", wav, tts.sample_rate)

# 4. With the dictionary.
set_lexicon("lexicon.json")
wav, _ = tts.synthesize(TEXT, voice, seed=0)
sf.write("after.wav", wav, tts.sample_rate)
```

If you do not call `set_lexicon`, the model uses `lexicon.json` in the folder you run from (or the file in `DONGLAOTTS_LEXICON`). You only need `set_lexicon` when the file lives elsewhere or you want to pass a `dict` from code: `set_lexicon({"zalo": "da lô"})`; `set_lexicon(None)` goes back to the default. Call it **before** generating speech.

**Command line and server** use the same file:

```bash
donglaotts say "Your OTP is 123456, please download the Zalo app." --voice bich-tinh --lexicon lexicon.json --out after.wav
donglaotts serve --lexicon lexicon.json
```

The dictionary applies to `say`, `synthesize`, `stream`, ONNX, GGUF, the server and `phonemize()`. The training data tools do not use it.
In the web UI: **Settings → Pronunciation dictionary** (add, delete, save; it writes this same file). REST: `GET` / `PUT /api/lexicon`.

**Reading the symbols when you write phonemes**
- `ˈ` primary stress, `ˌ` secondary stress, `ː` long vowel; spaces separate syllables/words, punctuation (`,` `.`) makes a pause.
- Vietnamese tones (with "ma"): level `mˈaː`, grave `mˌaː2`, hook `mˈaː4`, tilde `mˈaː5`, dot `mˈaː6`, acute `mˈaːɜ`. To change "mã" into "má", use `mˈaːɜ` instead of `mˈaː5`.
- Use only symbols that appear in the output of `phonemize` (a set of 73). An unknown symbol is skipped with a warning in the log.
- Write as little as possible: phonemes only for the wrong word, sea-g2p still reads the rest.

<details>
<summary>Advanced: give the model a whole phoneme string</summary>

To control a whole sentence, wrap the phoneme string in `Phonemes(...)`: it is read as it is (no dictionary, no normalisation, no sentence splitting, no added full stop); one value is one utterance of up to about 20 s.

```python
from donglaotts import Phonemes, phonemize

# 1. Get the phonemes of the sentence, then edit this string by hand (for example change one word).
ph = str(phonemize("Mã OTP của bạn là 123456."))

# 2. Give the whole phoneme string to the model, wrapped in Phonemes(...).
tts.synthesize(Phonemes(ph), voice, seed=0).save("fixed.wav")
```

Works with `synthesize`, `stream`, `synthesize_batch`, `stream_batch`, `OnnxTTS` and `CppTTS.synthesize_phonemes`. Command line: `donglaotts say "<phonemes>" --voice bich-tinh --phonemes`. REST: `POST /api/tts` with `phonemes=true` and the phoneme string as `text`.
</details>

### Web UI and REST API

Run the local web UI (everything stays on your machine, no account needed):

```bash
pip install "donglaotts[serve]"          # 1. install (web UI + REST API)
donglaotts serve                         # 2. run, then open http://127.0.0.1:8000
```

With no options the server uses `weights/v1` if that folder exists, otherwise it **downloads the weights from Hugging Face**
(`DongLao/DongLao-TTS-v1`, cached in `~/.cache/donglaotts`, change it with `DONGLAOTTS_HOME`). Each model in the **Model** box
is its own repository and is fetched only the first time you use it, so you never download a format you do not run:

| Model in the UI | Downloads | Needs |
|---|---|---|
| student / teacher (PyTorch) | the PyTorch repo (only the chosen variant + codec) | `donglaotts[serve]` (includes PyTorch) |
| student (ONNX) | `DongLao-TTS-v1-onnx`, 464 MiB | nothing else, no PyTorch at run time |
| student (GGUF f16 / q8_0 / f32) | `DongLao-TTS-v1-<precision>-gguf`, 60-152 MiB | the C++ runtime (see "GGUF in the web UI" below); f16 is marked **Recommended** |

Cloning a voice from your own recording with a GGUF model also fetches the 3 small encoder files of the ONNX repo (about 312 MiB); built-in voices need nothing.

```bash
# only the ONNX model
donglaotts serve --variants onnx
# a local folder made by `donglaotts download`
donglaotts serve --weights weights/v1
donglaotts serve --port 9000 --device cpu                 # another port / force CPU
# reachable from the network: always set a key
donglaotts serve --api-key $KEY --host 0.0.0.0
```

**The page opens at once, nothing is downloaded at start.** A model is downloaded (if it is not on disk yet) and loaded in the background when you pick it in the **Model** box, or the first time you press Generate; the status line shows "Downloading model…" / "Loading model…" and the download progress is printed in the terminal. Add `--preload` to load the first model before the page opens.
Stop the server with Ctrl+C. The web UI (Vietnamese/English, light/dark) lets you pick a built-in voice or clone one (upload or record), set language, model, sample rate (24 kHz, or 48 kHz with `pip install "donglaotts[sr]"`), speed, pitch, volume and the pauses between sentences and paragraphs (slider or typed value), generate, play the waveform and download; it also keeps a history, manages saved voices, edits the pronunciation dictionary and shows the device and memory in use.

<a id="gguf-in-the-web-ui"></a>
**GGUF in the web UI.** The three GGUF models appear in the **Model** box only when the C++ runtime (`libdtts_c.so` + `tools/dtts_py.py`) is found, in this order: `$DONGLAOTTS_CPP`, the `cpp/` folder of a source checkout, then `~/.cache/donglaotts/cpp` (`$DONGLAOTTS_HOME/cpp`). A plain `pip install` has no `cpp/` folder, so use one of:

```bash
# from a source checkout: installs the package, builds the runtime into ~/.cache/donglaotts/cpp, downloads every model
sudo apt install -y python3-venv cmake build-essential        # once (run `apt-get update` first on a fresh machine)
make install-server                                          # = bash scripts/install_server.sh
donglaotts serve --weights weights/v1

# or build once, install the wheel anywhere
bash scripts/build_artifacts.sh artifacts     # artifacts/donglaotts-*.whl + artifacts/donglaotts-runtime-x86-avx2-linux-<arch>.tar.gz
pip install "artifacts/donglaotts-1.1.1-py3-none-any.whl[serve]"
mkdir -p ~/.cache/donglaotts/cpp && tar -C ~/.cache/donglaotts/cpp -xzf artifacts/donglaotts-runtime-*.tar.gz
donglaotts serve
```

The runtime archive is built for `x86-avx2` (any Haswell / Zen 1 or newer CPU); `tools/build.sh native` is tuned to the build machine and may crash with "illegal instruction" on another one. `--variants gguf-f16` without the runtime stops with a message that says so.

**Test an installation like a new machine** (nothing from the source tree is used): `bash scripts/build_artifacts.sh /tmp/dist && bash scripts/test_wheel.sh /tmp/dist` installs the wheel in a fresh virtualenv with an empty model cache, starts the server and generates speech with every model (`scripts/smoke_test_server.sh [URL]` does the last part for a server that is already running). `bash scripts/test_in_docker.sh [ubuntu:22.04 debian:12 ...]` builds once and tests the same files in clean containers.

<table>
<tr>
<td width="50%"><img src="assets/screenshots/ui-dark-dictionary-en.png" alt="Pronunciation dictionary: fix how single words are read, saved to lexicon.json"><br><sub>Pronunciation dictionary: fix how single words are read, saved to lexicon.json</sub></td>
<td width="50%"><img src="assets/screenshots/ui-dark-history-en.png" alt="History: every generation is kept on the server; replay or download it any time"><br><sub>History: every generation is kept on the server; replay or download it any time</sub></td>
</tr>
</table>

**What the server keeps on your machine** (all of it in the folder you run `donglaotts serve` from, nothing is sent anywhere):
- `voices/`: the voices you saved (plus the cache of their encoded prompts, `voices/_latents/`). Change it with `--voices-dir`.
- `outputs/`: **every audio generated**, with its text and settings, so the history survives a restart. At most 1000 items (`--max-outputs`); turn it off with `--outputs-dir ""`. The text users type is stored there, so do not leave this folder public.
- `lexicon.json`: the pronunciation dictionary (`--lexicon`).
REST endpoints and examples: [docs/API.md](docs/API.md) (interactive docs at `/docs`).

### Change the port and address

By default the server only accepts connections from **the machine it runs on** (`127.0.0.1`, port `8000`). Change that with two options:

| Option | Default | Meaning |
|---|---|---|
| `--port` | `8000` | Port to listen on. Change it when another program already uses it. |
| `--host` | `127.0.0.1` | Network address the server binds to: `127.0.0.1` (this machine only), `0.0.0.0` (every network card, so other machines on the LAN can connect), or one specific IP of this machine (for example `192.168.1.20`). |

```bash
donglaotts serve --port 9000                                         # this machine, port 9000: http://127.0.0.1:9000
donglaotts serve --host 0.0.0.0 --port 9000 --api-key "$KEY"         # the whole LAN
donglaotts serve --host 192.168.1.20 --api-key "$KEY"                # only through this IP
```

Other machines open `http://<IP-of-the-server-machine>:<port>` (find the IP with `hostname -I` on Linux, `ipconfig` on Windows) and call the API with the header `Authorization: Bearer $KEY`. Open the port in the firewall if needed. The key can also be set with the `DONGLAOTTS_API_KEY` environment variable.

> **Security:** `0.0.0.0` or a network IP lets anyone on the network use the server (generate speech, upload or delete saved voices, read the history in `outputs/`). Always set `--api-key`; without one the server only prints a warning and still starts. Do not expose it directly to the Internet: put it behind a reverse proxy with HTTPS.

## Formats

Every format and precision is its **own Hugging Face repository**, so you download only what you need:

| Repository | Content | Use |
|---|---|---|
| `DongLao/DongLao-TTS-v1` | PyTorch student + teacher (safetensors fp32/bf16), training checkpoints, codec, phonemes | GPU/CPU, server, batches, resume, distil |
| `DongLao/DongLao-TTS-v1-onnx` | ONNX student (+ encoder, streaming decoder) | CPU with ONNX Runtime, no PyTorch |
| `DongLao/DongLao-TTS-v1-f32-gguf` / `-f16-gguf` / `-q8_0-gguf` | GGUF student, 152 / 77 / 60 MiB | C++ runtime in [cpp/](cpp/), real-time factor 0.036-0.043 on 4 CPU threads, 87-178 MiB RAM |
| [`DongLao/DongLao-TTS-v2`](https://huggingface.co/DongLao/DongLao-TTS-v2) | v2: PyTorch student + teacher, codec, speaker encoder | GPU/CPU, server, batches |
| [`DongLao/DongLao-TTS-v2-onnx`](https://huggingface.co/DongLao/DongLao-TTS-v2-onnx) | v2: ONNX student | CPU with ONNX Runtime, no PyTorch |
| [`-v2-f32-gguf`](https://huggingface.co/DongLao/DongLao-TTS-v2-f32-gguf) / [`-v2-f16-gguf`](https://huggingface.co/DongLao/DongLao-TTS-v2-f16-gguf) / [`-v2-q8_0-gguf`](https://huggingface.co/DongLao/DongLao-TTS-v2-q8_0-gguf) | v2: GGUF student | C++ / Rust runtime |

```bash
# -> weights/v1/{pytorch,onnx/student,gguf/student}
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch,onnx,f16-gguf
# ONNX
python -m donglaotts.onnx --model weights/v1/onnx/student --ref my_voice.wav --text "Xin chào"
# GGUF
cd cpp && tools/build.sh native && build-native/dtts_cli --model ../weights/v1/gguf/student/student-f16.gguf --voice voice.npy --phonemes-file lines.txt
```
Build them from your own checkpoint: `scripts/export_formats.sh weights/v1`; stage the repositories: `python scripts/prepare_hf.py --owner YOU`.
Audio samples (reference voice from the training sets -> cloned speech, Vietnamese / English / mixed), and the f16/q8_0 quality loss are in each model card; the speed, RAM and VRAM tables are in [Performance benchmarks](#performance-benchmarks) below. Details: [docs/FORMATS.md](docs/FORMATS.md).

## Use cases

- **Voicebots and voice prompts:** low-latency streaming on a CPU, Vietnamese and English terms in the same sentence.
- **Audiobooks, video narration and e-learning:** long text is split into sentences with punctuation-based pauses; batch mode for bulk work.
- **Local and on-device assistants:** the GGUF build runs in about 87-178 MiB of RAM with no GPU and no network once downloaded.
- **Bilingual products:** announcements, apps and games that mix Vietnamese and English.

Only clone voices you have the right to use, and disclose synthetic audio (see [Limitations and responsible use](#limitations-and-responsible-use)).

## Training datasets

The released weights were trained on these three corpora only (see [NOTICE](NOTICE) and the model cards):

| Dataset | Language | License |
|---|---|---|
| [DongLaoAudio-Vi-5000h](https://huggingface.co/DongLao/DongLaoAudio-Vi-5000h) | Vietnamese | Apache-2.0 |
| [DongLaoAudio-Vi-En-2000h](https://huggingface.co/DongLao/DongLaoAudio-Vi-En-2000h) | Vietnamese + English | CC BY 4.0 |
| [HiFiTTS-2](https://huggingface.co/datasets/nvidia/hifitts-2) (NVIDIA, third party; [arXiv 2506.04152](https://arxiv.org/abs/2506.04152)) | English | CC BY 4.0 |

## Architecture

```
reference clip ──codec.encode──► voice latents [T,64] ─┐
text ──sea-g2p──► phoneme ids ─────────────────────────┼─► causal transformer ─► flow head ─► next latent
                                                       │     (KV-cached, streaming)  └► EOS head
latents [N,64] @ 12.5 Hz ──codec.decode──► 24 kHz waveform
```

A causal transformer reads the phonemes and the voice prompt and predicts the next 64-d latent with a flow-matching head; an EOS head ends the sentence; a streaming codec decoder turns latents into 24 kHz audio while the backbone is still generating.
The `student` (6 layers) is distilled from the `teacher` (24 layers) with classifier-free guidance baked in. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/TRAINING.md](docs/TRAINING.md), [docs/FORMATS.md](docs/FORMATS.md).

## Train your own

Needs `pip install "donglaotts[all]"` (or `[data]` for align / pack / phonemize and `[export]` for export).

```bash
donglaotts align    data/my.jsonl data/my_aligned.jsonl --model <ctc-model-for-your-language>
donglaotts pack     data/my_aligned.jsonl --out data/my
donglaotts phonemize --train data/my/train_packed.jsonl --out-train data/my/phones_train \
                     --valid data/my/valid_aligned.jsonl --out-valid data/my/phones_valid
# 400k steps, resumes automatically
donglaotts train configs/train/teacher.yaml
# depth distillation, CFG baked in
donglaotts train configs/train/student.yaml
donglaotts export --teacher runs/teacher/checkpoint_00400000.pt --student runs/student/checkpoint_00200000.pt --out weights/mine
```

Details: [docs/DATA.md](docs/DATA.md), [docs/TRAINING.md](docs/TRAINING.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Helper scripts are in [scripts/](scripts/), runnable examples in [examples/](examples/).

## FAQ

**What is DongLao-TTS?**
An open-source Vietnamese-English text-to-speech model with zero-shot voice cloning, built to run fast on a CPU. See [Model specifications](#model-specifications).

**Can it run on a CPU without a GPU?**
Yes. The ONNX and GGUF builds need no GPU and no PyTorch; the GGUF q8_0 build generates speech 27.6 times faster than real time on 4 CPU threads in our benchmark ([Performance benchmarks](#performance-benchmarks)).

**Does it support Vietnamese-English code-switching?**
Yes: one sentence can mix both languages ("Xin chào, let's start the meeting at nine"). Text with Vietnamese letters is normalised before it is read; English-only text is read as written ([Limitations](#limitations-and-responsible-use)).

**Can I clone a voice from 5 seconds of audio?**
Yes. Give a clean recording of 3-10 s (up to 5 s are used) as the reference, or pick a built-in voice ([Quick start](#quick-start)).

**Can it run fully offline?**
Yes, after the weights are downloaded (`donglaotts download`, [Quick start](#command-line)). The server keeps everything on your machine.

**How much RAM does it need?**
About 87-178 MiB for GGUF and about 430 MiB for ONNX when a built-in or pre-encoded voice is used; cloning from a recording with GGUF also loads the ~312 MiB ONNX voice encoder ([Performance benchmarks](#performance-benchmarks)).

**What is the difference between GGUF and ONNX?**
Both run on a CPU without PyTorch. GGUF uses the small C++ runtime in [cpp/](cpp/) (lowest memory and fastest in our benchmark; f32, f16 and q8_0 precisions); ONNX needs only `pip install "donglaotts[onnx]"` and also supports batching ([Formats](#formats)).

**Does it support real-time streaming?**
Yes, with PyTorch, ONNX and GGUF; the first audio is ready after one 80 ms frame (TTFA 19-38 ms on a CPU in our benchmark) ([Python: streaming, batch](#python-streaming-batch-batch--streaming)).

**Is there an OpenAI-compatible API?**
Yes: `POST /v1/audio/speech` on `donglaotts serve`, next to the REST API and the web UI ([Web UI and REST API](#web-ui-and-rest-api), [docs/API.md](docs/API.md)).

**Which datasets were used for training?**
[DongLaoAudio-Vi-5000h, DongLaoAudio-Vi-En-2000h and HiFiTTS-2](#training-datasets).

**Can I use it commercially?**
The code and the weights are MIT-licensed, which allows commercial use. Keep the license and [NOTICE](NOTICE), respect the dataset licenses, and use only voices you have the right to use. This is not legal advice.

## Documentation

| Document | Content |
|---|---|
| [docs/API.md](docs/API.md) | REST API, OpenAI-compatible endpoint, curl / Python examples |
| [docs/FORMATS.md](docs/FORMATS.md) | PyTorch / ONNX / GGUF, CPU optimisation |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | model architecture and source layout |
| [docs/TRAINING.md](docs/TRAINING.md), [docs/DATA.md](docs/DATA.md) | training and data preparation |
| [docs/RELEASE.md](docs/RELEASE.md) | releasing to Hugging Face and PyPI |
| [cpp/README.en.md](cpp/README.en.md) | C++ / GGUF runtime |
| [rust/README.en.md](rust/README.en.md) | Rust / GGUF runtime (single binary, CPU) |
| [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.en.md](CONTRIBUTING.en.md) · [SECURITY.md](SECURITY.md) | changes, contributing, reporting vulnerabilities |

## Limitations and responsible use

- The voice prompt is not noise-robust: use a clean, close-mic reference. Quality follows the reference.
- Text with Vietnamese letters is normalised before it is read (numbers, dates and units are spoken out). Text with only English letters is read as written: spell out numbers, dates and abbreviations (`nine a m`, not `9 am`). A word that is read wrongly goes into the [pronunciation dictionary](#fix-pronunciation-json-dictionary-applied-on-every-run).
- Each sentence is capped at 20 s (`--max-seconds`); long text is split into sentences automatically, with a pause by punctuation between them (default 400 ms after a sentence, 700 ms after a line break; adjustable).
- Zero-shot cloning can imitate real people. Use only voices you have the right to use and disclose synthetic audio.

## References and acknowledgements

DongLao-TTS stands on these projects; please cite and credit them when you use this work.

- **Pocket TTS** (Kyutai, MIT): the causal-transformer + flow-head design on continuous latents, the streaming modules and the
  teacher/student (depth distillation, classifier-free guidance baked in) recipe. https://github.com/kyutai-labs/pocket-tts · https://huggingface.co/kyutai/pocket-tts
- **CuteTTS** (OPPO, Apache-2.0): the 64-d audio VAE whose encoder is the frozen encoder of our codec. https://huggingface.co/OPPOer/CuteTTS
  (its VAE layers are derived from the Descript Audio Codec, MIT).
- **Lagrangian Self Distillation** (arXiv 2505.18825): the one-step flow-head objective. **Polar Express** (arXiv 2505.16932): the orthogonalisation used by our Muon optimiser.
  **SimpleMLPAdaLN** head (arXiv 2406.11838) and **RoPE** (arXiv 2104.09864).
- **sea-g2p** (Apache-2.0): Vietnamese + English grapheme-to-phoneme front end. **ggml** (MIT): the C++ CPU runtime.
- Training data: [DongLaoAudio-Vi-5000h](https://huggingface.co/datasets/DongLao/DongLaoAudio-Vi-5000h) (Apache-2.0), [DongLaoAudio-Vi-En-2000h](https://huggingface.co/datasets/DongLao/DongLaoAudio-Vi-En-2000h) (CC BY 4.0), [HiFiTTS-2](https://huggingface.co/datasets/nvidia/hifitts-2) (CC BY 4.0, [arXiv 2506.04152](https://arxiv.org/abs/2506.04152)) (see the model card and `NOTICE`).

Full license notes: [NOTICE](NOTICE).

## Citation

```bibtex
@misc{donglaotts2026,
  title        = {DongLao-TTS: Zero-shot Vietnamese and English Text-to-Speech with Code-switching},
  author       = {Y Hop Nguyen and Van Toi Giap and Nhat Nam Mai},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/DongLao/DongLao-TTS-v1}},
  note         = {Code: https://github.com/DongLaoAI/donglao-tts}
}
```
(also in [CITATION.cff](CITATION.cff))

## License

Code: MIT ([LICENSE](LICENSE), third-party credits in [NOTICE](NOTICE)).
Weights: MIT as well (see the model cards).
