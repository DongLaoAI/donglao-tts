<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/DongLaoAI/donglao-tts/main/assets/logo_dark.svg">
    <img src="https://raw.githubusercontent.com/DongLaoAI/donglao-tts/main/assets/logo.svg" width="480" alt="DongLao-TTS">
  </picture>
</p>

# DongLao-TTS

Open-source zero-shot text-to-speech for **Vietnamese and English, including code-switching**
("Xin chào, let's start the meeting at nine"). Give it a ~5 s reference clip and a text; get speech in that voice.

[Tiếng Việt](README.md) | **English** · [Docs](docs/README.md) · [Weights](https://huggingface.co/DongLao/DongLao-TTS-v1)

- **Two models.** `student` (6 layers, 28.6M params, fast, default) and `teacher` (24 layers, 85.2M params, best quality).
- **Every way to use it.** One-line CLI, Python API, REST API (+ OpenAI-style endpoint) and a web UI.
- **Reproducible.** Full training recipes for teacher and student, plus the data pipeline (align → pack → phonemize).
- **Small and readable.** Causal transformer over 64-d latents at 12.5 Hz, flow-matching head, phoneme input.

> v1 = first public release. Weights are published separately on Hugging Face (see [docs/RELEASE.md](docs/RELEASE.md)).

## Install

```bash
pip install "donglaotts[torch]"   # PyTorch inference (student + teacher); or: uv pip install "donglaotts[torch]"
pip install "donglaotts[onnx]"    # CPU only, NO PyTorch (ONNX runtime, about 250 MB installed)
pip install "donglaotts[serve]"   # web UI + REST API (includes PyTorch)
pip install "donglaotts[all]"     # everything: torch, onnx, serve, export, data tools
uvx --from "donglaotts[serve]" donglaotts serve    # run without installing (uv)
uv add "donglaotts[torch]"                          # add to a uv project
pip install "donglaotts[torch] @ git+https://github.com/DongLaoAI/donglao-tts"   # latest from git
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

```bash
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch   # weights -> weights/v1/pytorch (student + codec); or onnx / f16-gguf
donglaotts say "Xin chào các bạn, hôm nay trời đẹp quá. Let's test the meeting at nine." \
    --voice my_voice.wav --out hello.wav
```

`--voice` is any 3–10 s clean clip (up to 5 s are used, ended at a pause). Use `--variant teacher` for the best quality.

### Python

```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("weights/v1")          # or "DongLao/DongLao-TTS-v1"; variant="teacher"
voice = tts.encode_voice("my_voice.wav")                # reuse it: tts.save_voice("me.npy", voice)
out = tts.synthesize("Xin chào, đây là DongLao-TTS.", voice, seed=0)
out.save("hello.wav")                                   # out.audio (numpy), out.sample_rate (24000)
```

### Built-in voices (no recording needed)

Named synthetic voices (female and male, several ages) are included; pick one with `preset:<id>`:

```bash
donglaotts voices                                              # list: id, name, gender, age, pitch, region
donglaotts say "Xin chào các bạn." --voice preset:hoang-nam --out hello.wav
```
```python
voice = DongLaoTTS.load_voice("preset:hoang-nam")              # OnnxTTS.load_voice(...) too; donglaotts.voices.presets() lists them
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
outs = tts.synthesize_batch(["Câu thứ nhất.", "Câu thứ hai."], voice, seed=0)    # list of Synthesis

# many sentences at once AND streaming: each text is returned as soon as its audio exists
pieces = {}
for i, piece, last in tts.stream_batch(["Vâng.", "Hôm nay trời đẹp, chúng ta cùng đi dạo nhé."], voice, seed=0):
    pieces.setdefault(i, []).append(piece)               # i = which text; last=True ends that text
```

Short texts finish early and are returned at once; they do not wait for the longest text of the batch. `OnnxTTS` has the same three calls
(`stream`, `synthesize_batch`, `stream_batch`; see the [ONNX model card](https://huggingface.co/DongLao/DongLao-TTS-v1-onnx) and [docs/FORMATS.md](docs/FORMATS.md)).
Measured latencies and throughput: [docs/bench/bench_stream_batch.json](docs/bench/bench_stream_batch.json).

### Fix a mispronounced word (correct the phonemes yourself)

Text is turned into phonemes by [sea-g2p](https://github.com/pnnbao97/sea-g2p). Nothing is hard-wired: look at the reading, correct it, and feed the corrected phonemes to the model.

```python
from donglaotts import Phonemes, phonemize

ph = phonemize("Xin chào, đây là DongLao-TTS.")    # the reading the model would use (a str you can print and edit)
print(ph)
ph = ph.replace("old", "new")                          # correct the wrong word (or take the right reading from sea-g2p: G2P(lang="vi").convert("..."))
tts.synthesize(Phonemes(ph), voice, seed=0).save("fixed.wav")    # also works in stream, stream_batch, synthesize_batch, OnnxTTS and CppTTS.synthesize_phonemes
```

`Phonemes(...)` is spoken as it is (no normalisation, no sentence splitting, no added full stop); one value is one utterance of at most about 20 s.
From the command line: `donglaotts say "Xin chào" --voice me.wav --show-phonemes` prints the reading, `donglaotts say "<phonemes>" --voice me.wav --phonemes` speaks a corrected one.
Over REST: `POST /api/phonemize` (form field `text`) returns `{"phonemes": "..."}`, then `POST /api/tts` with `phonemes=true` and the corrected string as `text`.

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
donglaotts serve --variants onnx                          # only the ONNX model (first one loads at start)
donglaotts serve --weights weights/v1                     # a local folder made by `donglaotts download`
donglaotts serve --port 9000 --device cpu                 # another port / force CPU
donglaotts serve --api-key $KEY --host 0.0.0.0            # reachable from the network: always set a key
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
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch,onnx,f16-gguf       # -> weights/v1/{pytorch,onnx/student,gguf/student}
python -m donglaotts.onnx --model weights/v1/onnx/student --ref my_voice.wav --text "Xin chào"      # ONNX
cd cpp && tools/build.sh native && build-native/dtts_cli --model ../weights/v1/gguf/student/student-f16.gguf --voice voice.npy --phonemes-file lines.txt   # GGUF
```
Build them from your own checkpoint: `scripts/export_formats.sh weights/v1`; stage the repositories: `python scripts/prepare_hf.py --owner YOU`.
Audio samples (reference voice from the training sets -> cloned speech, Vietnamese / English / mixed), speed per sample and per batch with RAM and VRAM, and the f16/q8_0 quality loss are in each model card. Details: [docs/FORMATS.md](docs/FORMATS.md).

## Train your own

```bash
donglaotts align    data/my.jsonl data/my_aligned.jsonl --model <ctc-model-for-your-language>
donglaotts pack     data/my_aligned.jsonl --out data/my
donglaotts phonemize --train data/my/train_packed.jsonl --out-train data/my/phones_train \
                     --valid data/my/valid_aligned.jsonl --out-valid data/my/phones_valid
donglaotts train configs/train/teacher.yaml             # 400k steps, resumes automatically
donglaotts train configs/train/student.yaml             # depth distillation, CFG baked in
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
