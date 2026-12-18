<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg">
    <img src="assets/logo.svg" width="480" alt="DongLao-TTS">
  </picture>
</p>

# DongLao-TTS

Open-source zero-shot text-to-speech for **Vietnamese and English, including code-switching**
("Xin chào, let's start the meeting at nine"). Give it a ~5 s reference clip and a text; get speech in that voice.

> **Fast and light on a plain CPU, no GPU needed.** The student model has only **28.6M parameters**. The ONNX and GGUF builds (no PyTorch)
> deliver a **TTFA (time to first audio) under 50 ms** when streaming, generate speech **about 15–25 times faster than real time** on 4 CPU threads
> (one minute of audio in roughly 2.5–4 seconds) and use only **87–178 MiB of RAM (GGUF)** or about **430 MiB (ONNX)**. The GGUF q8_0 build is 60 MiB on disk.

[![CI](https://github.com/DongLaoAI/donglao-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/DongLaoAI/donglao-tts/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/donglaotts?logo=pypi&logoColor=white&cacheSeconds=3600)](https://pypi.org/project/donglaotts/) [![Python](https://img.shields.io/pypi/pyversions/donglaotts?logo=python&logoColor=white&cacheSeconds=3600)](https://pypi.org/project/donglaotts/) [![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE) [![GitHub](https://img.shields.io/badge/GitHub-donglao--tts-181717?logo=github&logoColor=white)](https://github.com/DongLaoAI/donglao-tts)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DongLaoAI/donglao-tts/blob/main/examples/quickstart.ipynb) [![Hugging Face PyTorch](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-PyTorch-orange)](https://huggingface.co/DongLao/DongLao-TTS-v1) [![Hugging Face ONNX](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ONNX-blue)](https://huggingface.co/DongLao/DongLao-TTS-v1-onnx) [![Hugging Face GGUF%20f16](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-GGUF%20f16-brightgreen)](https://huggingface.co/DongLao/DongLao-TTS-v1-f16-gguf) [![Hugging Face GGUF%20q8__0](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-GGUF%20q8__0-yellowgreen)](https://huggingface.co/DongLao/DongLao-TTS-v1-q8_0-gguf)

[Tiếng Việt](README.md) | **English** · [Docs](docs/README.md) · [Weights](https://huggingface.co/DongLao/DongLao-TTS-v1)

- **Two models.** `student` (6 layers, 28.6M params, fast, default) and `teacher` (24 layers, 85.2M params, best quality).
- **Every way to use it.** One-line CLI, Python API, REST API (+ OpenAI-style endpoint) and a web UI.
- **Reproducible.** Full training recipes for teacher and student, plus the data pipeline (align → pack → phonemize).
- **Small and readable.** Causal transformer over 64-d latents at 12.5 Hz, flow-matching head, phoneme input.

> v1 = first public release. Weights are published separately on Hugging Face (see [docs/RELEASE.md](docs/RELEASE.md)).

## Contents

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
- [Speed](#speed)
  - [One sentence](#one-sentence)
  - [Many sentences at once](#many-sentences-at-once)
- [Train your own](#train-your-own)
- [Limitations](#limitations)
- [References and acknowledgements](#references-and-acknowledgements)
- [Citation](#citation)
- [License](#license)

<p align="center"><img src="assets/screenshots/ui-dark-tts-en.png" alt="DongLao Studio web UI (dark mode): text to speech" width="900"></p>

<p align="center"><em>DongLao-TTS user interface</em></p>

## Install

```bash
# PyTorch inference (student + teacher); or: uv pip install "donglaotts[torch]"
pip install "donglaotts[torch]"
# CPU only, NO PyTorch (ONNX runtime, about 220 MB installed)
pip install "donglaotts[onnx]"
pip install "donglaotts[serve]"   # web UI + REST API (includes PyTorch)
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
| `serve` | `torch` + FastAPI, uvicorn | `donglaotts serve` |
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

### Command line

```bash
donglaotts say "Xin chào các bạn, hôm nay trời đẹp quá. Let's test the meeting at nine." \
    --voice preset:hoang-nam --weights DongLao/DongLao-TTS-v1 --out hello.wav
# ONNX, no PyTorch
donglaotts say "Xin chào các bạn." --voice preset:hoang-nam \
    --weights DongLao/DongLao-TTS-v1-onnx --out hello.wav
```

`--voice` is a built-in voice (`preset:<id>`, see [Built-in voices](#built-in-voices-no-recording-needed)) or your own clean 3–10 s clip
(up to 5 s are used, ended at a pause). Add `--variant teacher` for the best quality (PyTorch, see below for downloading the teacher).

To download ahead and run offline:

```bash
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch,onnx          # student only
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch --variants student,teacher   # add the teacher
donglaotts say "Xin chào." --voice preset:hoang-nam --weights weights/v1 --out a.wav                    # PyTorch
donglaotts say "Xin chào." --voice preset:hoang-nam --weights weights/v1 --backend onnx --out a.wav     # ONNX
```

Only the student is downloaded by default; `--variant teacher` needs the teacher downloaded as above. The ONNX build only has the student. GGUF is used from Python (see below).

### Python

Each format below has **two examples that run as they are**, copy the whole block:
- **Built-in voice:** uses the voice `hoang-nam` (full list in [Built-in voices](#built-in-voices-no-recording-needed)).
- **Your own voice (voice cloning):** clones a voice from a clean recording (wav/flac/ogg) of 3–10 s; the model uses at most 5 s, cut at a pause.

Pick one format. Weights download themselves from Hugging Face the first time.

#### A. PyTorch (GPU or CPU)

*Built-in voice:*

```python
from donglaotts import DongLaoTTS

# 1. Load the model. For the best quality add: variant="teacher"
tts = DongLaoTTS.from_pretrained("DongLao/DongLao-TTS-v1")

# 2. Pick a built-in voice.
voice = DongLaoTTS.load_voice("preset:hoang-nam")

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
voice = OnnxTTS.load_voice("preset:hoang-nam")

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
from donglaotts.voices import load_preset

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
wav, info = tts.synthesize("Xin chào, đây là DongLao-TTS.", load_preset("hoang-nam"), seed=0)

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

Per-format details: [Formats](#formats) and [docs/FORMATS.md](docs/FORMATS.md).

### Built-in voices (no recording needed)

Named synthetic voices (female and male, several ages) are included; pick one with `preset:<id>`:

```bash
# list: id, name, gender, age, pitch, region
donglaotts voices
donglaotts say "Xin chào các bạn." --voice preset:hoang-nam --out hello.wav
```
```python
# `tts` is the model loaded in the Python section above.
# List the built-in voices:
from donglaotts.voices import presets
print([p["id"] for p in presets()][:5])

# Use one (OnnxTTS.load_voice accepts "preset:<id>" too):
voice = DongLaoTTS.load_voice("preset:hoang-nam")
tts.synthesize("Xin chào các bạn.", voice, seed=0).save("hello.wav")
```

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
voice = DongLaoTTS.load_voice("preset:hoang-nam")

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
voice = OnnxTTS.load_voice("preset:hoang-nam")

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
from donglaotts.voices import load_preset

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
voice = load_preset("hoang-nam")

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
donglaotts say "Your OTP is 123456, please download the Zalo app." --voice preset:hoang-nam --lexicon lexicon.json --out after.wav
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

Works with `synthesize`, `stream`, `synthesize_batch`, `stream_batch`, `OnnxTTS` and `CppTTS.synthesize_phonemes`. Command line: `donglaotts say "<phonemes>" --voice preset:hoang-nam --phonemes`. REST: `POST /api/tts` with `phonemes=true` and the phoneme string as `text`.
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
| student (GGUF f16 / q8_0 / f32) | `DongLao-TTS-v1-<precision>-gguf`, 60-152 MiB | the C++ runtime built once (`cd cpp && tools/build.sh native`, see [cpp/README.en.md](cpp/README.en.md)) |

Cloning a voice from your own recording with a GGUF model also fetches the 3 small encoder files of the ONNX repo (about 312 MiB); built-in voices need nothing.

```bash
# only the ONNX model (first one loads at start)
donglaotts serve --variants onnx
# a local folder made by `donglaotts download`
donglaotts serve --weights weights/v1
donglaotts serve --port 9000 --device cpu                 # another port / force CPU
# reachable from the network: always set a key
donglaotts serve --api-key $KEY --host 0.0.0.0
```

The first start downloads the first model, so the page opens a bit later (progress is printed in the terminal).
Stop the server with Ctrl+C. The web UI (Vietnamese/English, light/dark) lets you pick a built-in voice or clone one (upload or record), set language, model, speed, pitch, volume and the pauses between sentences and paragraphs (slider or typed value), generate, play the waveform and download; it also keeps a history, manages saved voices, edits the pronunciation dictionary and shows the device and memory in use.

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

```bash
# -> weights/v1/{pytorch,onnx/student,gguf/student}
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch,onnx,f16-gguf
# ONNX
python -m donglaotts.onnx --model weights/v1/onnx/student --ref my_voice.wav --text "Xin chào"
# GGUF
cd cpp && tools/build.sh native && build-native/dtts_cli --model ../weights/v1/gguf/student/student-f16.gguf --voice voice.npy --phonemes-file lines.txt
```
Build them from your own checkpoint: `scripts/export_formats.sh weights/v1`; stage the repositories: `python scripts/prepare_hf.py --owner YOU`.
Audio samples (reference voice from the training sets -> cloned speech, Vietnamese / English / mixed), and the f16/q8_0 quality loss are in each model card; the speed, RAM and VRAM tables are in [Speed](#speed) below. Details: [docs/FORMATS.md](docs/FORMATS.md).

## Speed

Measured on an AMD Threadripper 9960X CPU (4 threads) and an NVIDIA RTX 5090 GPU.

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

## Limitations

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
