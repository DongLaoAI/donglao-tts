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
> deliver the **first audio in under 50 ms** when streaming, generate speech **about 15–25 times faster than real time** on 4 CPU threads
> (one minute of audio in roughly 2.5–4 seconds) and use only **87–178 MiB of RAM (GGUF)** or about **430 MiB (ONNX)**. The GGUF q8_0 build is 60 MiB on disk.
>
> <sub>Measured on an AMD Threadripper 9960X, 4 threads, 4–5 s sentences, RAM is the process memory while reading one sentence; a busy machine can be about 20% slower. "First audio" is measured with ONNX `stream`
> and with GGUF through the C API / `dtts_cli` (the Python GGUF wrapper currently returns the whole sentence at once). Full table: [Formats and speed](#formats).</sub>

[![CI](https://github.com/DongLaoAI/donglao-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/DongLaoAI/donglao-tts/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/donglaotts?logo=pypi&logoColor=white&cacheSeconds=3600)](https://pypi.org/project/donglaotts/) [![Python](https://img.shields.io/pypi/pyversions/donglaotts?logo=python&logoColor=white&cacheSeconds=3600)](https://pypi.org/project/donglaotts/) [![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE) [![GitHub](https://img.shields.io/badge/GitHub-donglao--tts-181717?logo=github&logoColor=white)](https://github.com/DongLaoAI/donglao-tts)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DongLaoAI/donglao-tts/blob/main/examples/quickstart.ipynb) [![Hugging Face PyTorch](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-PyTorch-orange)](https://huggingface.co/DongLao/DongLao-TTS-v1) [![Hugging Face ONNX](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ONNX-blue)](https://huggingface.co/DongLao/DongLao-TTS-v1-onnx) [![Hugging Face GGUF%20f16](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-GGUF%20f16-brightgreen)](https://huggingface.co/DongLao/DongLao-TTS-v1-f16-gguf) [![Hugging Face GGUF%20q8__0](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-GGUF%20q8__0-yellowgreen)](https://huggingface.co/DongLao/DongLao-TTS-v1-q8_0-gguf)

[Tiếng Việt](README.md) | **English** · [Docs](docs/README.md) · [Weights](https://huggingface.co/DongLao/DongLao-TTS-v1)

- **Two models.** `student` (6 layers, 28.6M params, fast, default) and `teacher` (24 layers, 85.2M params, best quality).
- **Every way to use it.** One-line CLI, Python API, REST API (+ OpenAI-style endpoint) and a web UI.
- **Reproducible.** Full training recipes for teacher and student, plus the data pipeline (align → pack → phonemize).
- **Small and readable.** Causal transformer over 64-d latents at 12.5 Hz, flow-matching head, phoneme input.

> v1 = first public release. Weights are published separately on Hugging Face (see [docs/RELEASE.md](docs/RELEASE.md)).

## Install

```bash
# PyTorch inference (student + teacher); or: uv pip install "donglaotts[torch]"
pip install "donglaotts[torch]"
# CPU only, NO PyTorch (ONNX runtime, about 250 MB installed)
pip install "donglaotts[onnx]"
pip install "donglaotts[serve]"   # web UI + REST API (includes PyTorch)
pip install "donglaotts[all]"     # everything: torch, onnx, serve, export, data tools
uvx --from "donglaotts[serve]" donglaotts serve    # run without installing (uv)
uv add "donglaotts[torch]"                          # add to a uv project
# latest from git
pip install "donglaotts[torch] @ git+https://github.com/DongLaoAI/donglao-tts"
```

Python ≥ 3.10. The core package is light (phonemes, CLI, C++ wrapper); the model runtime is an extra:

| Extra | Adds | Use it for |
|---|---|---|
| `torch` | PyTorch, torchaudio, ... | `DongLaoTTS` (GPU or CPU), student and teacher |
| `onnx` | onnxruntime | `OnnxTTS`, CPU, no PyTorch |
| `serve` | `torch` + FastAPI, uvicorn | `donglaotts serve` |
| `export` | `torch` + onnx | `donglaotts export-onnx` |
| `data` | `torch` + transformers | `donglaotts align / pack`, training data |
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

**PyTorch** (GPU or CPU):

```python
from donglaotts import DongLaoTTS

# downloads itself; variant="teacher" for the best quality
tts = DongLaoTTS.from_pretrained("DongLao/DongLao-TTS-v1")
voice = DongLaoTTS.load_voice("preset:hoang-nam")            # built-in voice
# or your own (save it: tts.save_voice("me.npy", voice)):
# voice = tts.encode_voice("my_voice.wav")
out = tts.synthesize("Xin chào, đây là DongLao-TTS.", voice, seed=0)
# out.audio (numpy), out.sample_rate (24000)
out.save("hello.wav")
```

**ONNX** (CPU, no PyTorch):

```python
from donglaotts.onnx import OnnxTTS

# downloads itself (464 MiB)
tts = OnnxTTS.from_pretrained("DongLao/DongLao-TTS-v1-onnx")
# or your own: tts.encode_voice("my_voice.wav")
voice = OnnxTTS.load_voice("preset:hoang-nam")
# float32 numpy, 24 kHz, long text is split
wav = tts.synthesize_long("Xin chào, đây là DongLao-TTS.", voice, seed=0)
tts.save("hello.wav", wav)
```

**GGUF** (C++ runtime, lightest; build it once, needs cmake and a C++17 compiler):

```bash
git clone https://github.com/DongLaoAI/donglao-tts
cd donglao-tts/cpp && tools/build.sh native && cd ../..
pip install "donglaotts[onnx]" huggingface_hub soundfile
```
```python
import sys

import soundfile as sf
from huggingface_hub import snapshot_download

sys.path.insert(0, "donglao-tts/cpp/tools")
from dtts_py import CppTTS
from donglaotts.voices import load_preset

# downloads itself (77 MiB); q8_0: 60 MiB
model = snapshot_download("DongLao/DongLao-TTS-v1-f16-gguf")
tts = CppTTS(
    f"{model}/student-f16.gguf",
    lib="donglao-tts/cpp/build-native/libdtts_c.so",
    vocab=f"{model}/phonemes.json",
)
wav, info = tts.synthesize("Xin chào, đây là DongLao-TTS.", load_preset("hoang-nam"), seed=0)
sf.write("hello.wav", wav, tts.sample_rate)
```

Your own voice with GGUF: `VoiceEncoder.from_pretrained("DongLao/DongLao-TTS-v1-onnx").encode("my_voice.wav")` downloads only the 3 small encoder files (no PyTorch).
Per-format details: [Formats](#formats) and [docs/FORMATS.md](docs/FORMATS.md).

### Built-in voices (no recording needed)

Named synthetic voices (female and male, several ages) are included; pick one with `preset:<id>`:

```bash
# list: id, name, gender, age, pitch, region
donglaotts voices
donglaotts say "Xin chào các bạn." --voice preset:hoang-nam --out hello.wav
```
```python
# OnnxTTS.load_voice(...) too; donglaotts.voices.presets() lists them
voice = DongLaoTTS.load_voice("preset:hoang-nam")
tts.synthesize("Xin chào các bạn.", voice, seed=0).save("hello.wav")
```

In the web UI the **Choose a voice** panel lists every voice (search, gender / region / age filters, favourites, recent, ▶ plays the original clip). The region label (`Bắc` / `Nam`) is empty by default
because the source bank has no regional labels: listen, then set it in **Manage voices** (it is stored in your voices folder). *Clone voice (upload)* and *Clone voice (record)* clone any voice from a clip.

### Python: batch, streaming, batch + streaming

```python
# one sentence streamed: audio pieces as soon as they are generated (PyTorch and ONNX)
for piece in tts.stream("Nghe ngay khi vừa có âm thanh.", voice, seed=0):
    play(piece)                                          # float32 numpy, 24 kHz

# many sentences at once (throughput mode, best on a GPU)
# list of Synthesis
outs = tts.synthesize_batch(["Câu thứ nhất.", "Câu thứ hai."], voice, seed=0)

# many sentences at once AND streaming: each text is returned as soon as its audio exists
pieces = {}
texts = ["Vâng.", "Hôm nay trời đẹp, chúng ta cùng đi dạo nhé."]
for i, piece, last in tts.stream_batch(texts, voice, seed=0):
    # i = which text; last=True ends that text
    pieces.setdefault(i, []).append(piece)
```

Short texts finish early and are returned at once; they do not wait for the longest text of the batch. `OnnxTTS` has the same three calls
(`stream`, `synthesize_batch`, `stream_batch`; see the [ONNX model card](https://huggingface.co/DongLao/DongLao-TTS-v1-onnx) and [docs/FORMATS.md](docs/FORMATS.md)).
Measured latencies and throughput: [docs/bench/bench_stream_batch.json](docs/bench/bench_stream_batch.json).

### Fix a mispronounced word (correct the phonemes yourself)

Text is turned into phonemes by [sea-g2p](https://github.com/pnnbao97/sea-g2p). Nothing is hard-wired: look at the reading, correct it, and feed the corrected phonemes to the model.
Abbreviations and foreign names are the most common cases. The example below fixes two words in one sentence.

**Step 1. See how the model will read the text**

```python
from donglaotts import Phonemes, phonemize

text = "Mã OTP của bạn là 123456, vui lòng tải ứng dụng Zalo."
ph = phonemize(text)
print(ph)
# mˈaː5 ˈo t̪ˈe fˈe kˌuə4 bˈaː6n lˌaː2 mˈo6t̪ tʃˈam ... vˈuj lˈɔ2ŋ t̪ˈaː4j ˈyɜŋ zˈu6ŋ zˈɑːloʊ.
```

Each word is a group of symbols separated by spaces. Two readings are not what we want:
- `OTP` became `ˈo t̪ˈe fˈe` ("ô tê phê": letters read the Vietnamese way), but we want "oh-tee-pee".
- `Zalo` became `zˈɑːloʊ` (English style), but we want "da-lô".

**Step 2. Get the right reading without learning the symbols**: let sea-g2p read another spelling of the same word.

```python
# ˈoʊ tˈiː pˈiː   (letters spelled the English way)
print(phonemize("oh tee pee", "en"))
# zˈaː lˈo         (spelled the way it sounds in Vietnamese)
print(phonemize("da lô", "vi"))
```

**Step 3. Replace only the wrong part and speak it**

```python
fixed = str(ph).replace("ˈo t̪ˈe fˈe", "ˈoʊ tˈiː pˈiː").replace("zˈɑːloʊ", "zˈaː lˈo")

from donglaotts import DongLaoTTS
tts = DongLaoTTS.from_pretrained("DongLao/DongLao-TTS-v1")
voice = DongLaoTTS.load_voice("preset:hoang-nam")
tts.synthesize(Phonemes(fixed), voice, seed=0).save("fixed.wav")
```

When there are many fixes, build the string from parts and write the phonemes only where needed:

```python
parts = [
    phonemize("Mã"),
    "ˈoʊ tˈiː pˈiː",                                       # OTP, written by hand
    phonemize("của bạn là 123456, vui lòng tải ứng dụng"),
    "zˈaː lˈo.",                                           # Zalo, written by hand
]
tts.synthesize(Phonemes(" ".join(str(p) for p in parts)), voice, seed=0).save("fixed.wav")
```

**Reading the symbols**
- `ˈ` primary stress, `ˌ` secondary stress, `ː` long sound; spaces separate syllables/words, punctuation (`,` `.`) makes a pause.
- Vietnamese tones (on "ma"): level `mˈaː`, grave `mˌaː2`, hook `mˈaː4`, tilde `mˈaː5`, dot `mˈaː6`, acute `mˈaːɜ`. To turn "mã" into "má", replace `mˈaː5` with `mˈaːɜ`.
- Only use symbols that `phonemize` itself produces (the 73-symbol set). Unknown symbols are dropped with a warning in the log.
- Change as little as possible: replace only the wrong part and keep the rest.

`Phonemes(...)` is read as it is (no normalization, no sentence splitting, no added full stop); one value is one utterance of up to about 20 s.
It works with `synthesize`, `stream`, `synthesize_batch`, `stream_batch`, `OnnxTTS` and `CppTTS.synthesize_phonemes`.
Command line: `donglaotts say "Xin chào" --voice preset:hoang-nam --show-phonemes` prints the reading, `donglaotts say "<phoneme>" --voice preset:hoang-nam --phonemes` speaks the corrected string.
Over REST: `POST /api/phonemize` (field `text`) returns `{"phonemes": "..."}`, then `POST /api/tts` with `phonemes=true` and the corrected string as `text`.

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
Stop the server with Ctrl+C. The web UI (Vietnamese/English, light/dark) lets you pick a built-in voice or clone one (upload or record), set language, model, speed, pitch and volume, generate, play the waveform and download; it also keeps a history, manages saved voices and shows the device and memory in use.
REST endpoints and examples: [docs/API.md](docs/API.md) (interactive docs at `/docs`).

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
Audio samples (reference voice from the training sets -> cloned speech, Vietnamese / English / mixed), speed per sample and per batch with RAM and VRAM, and the f16/q8_0 quality loss are in each model card. Details: [docs/FORMATS.md](docs/FORMATS.md).

## Train your own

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
- Text is read as written: spell out numbers, dates and abbreviations in the target language (no built-in normaliser).
- Each sentence is capped at 20 s (`--max-seconds`); long text is split into sentences automatically.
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
- Training data: DongLaoAudio-Vi-5000h, DongLaoAudio-Vi-En-2000h, HiFiTTS-2 (see the model card and `NOTICE`).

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
