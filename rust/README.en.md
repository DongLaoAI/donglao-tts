**English** | [Tiếng Việt](README.md)

# DongLao-TTS Rust runtime (GGUF, CPU)

Runs the **student** on a CPU from a single executable: no Python, ONNX Runtime, ggml, cmake or `dlopen`. It reads the same GGUF files and
`voice.npy` as the [C++ runtime](../cpp/README.en.md); the text front end (sea-g2p, also written in Rust) is compiled in.

- **Streaming**: the decoder runs alongside the model, so the first audio is ready right after the first frame.
- **Batching** (`--batch N`, `Engine::synthesize_batch`): sentences share every pass over the weights; when one ends the next takes its place.
- Hand-written SIMD kernels for AVX2 and AVX-512, chosen at run time; other CPUs use a portable version.

## Build
```bash
cd rust && cargo build --release                 # -> target/release/dtts   (Rust >= 1.89)
cargo build --release --no-default-features      # phoneme input only; memmap2 is then the only dependency
```

## Run
```bash
target/release/dtts --model student-q8_0.gguf --voice voice.npy --g2p-dict sea_g2p.bin --text "Xin chào các bạn." --out out.wav
target/release/dtts --model student-q8_0.gguf --voice voice.npy --phonemes-file lines.txt --out-dir out --threads 4 --batch 8
```
- Model: `donglaotts download DongLao/DongLao-TTS-v1 --formats q8_0-gguf` (or `f16-gguf`, `f32-gguf`).
- `voice.npy`: see [cpp/README.en.md](../cpp/README.en.md); or make one from a recording with the Python package below (`clone_voice`, `save_voice`).
- `sea_g2p.bin` (63 MB) is inside the Python wheel `sea-g2p==0.10.0`; its path can also be given in `DTTS_G2P_DICT`.
- Long text is split into sentences with silences in between, like `donglaotts.text.split_chunks`. The `dtts` command does not
  support the pronunciation dictionary (`lexicon.json`) yet.

As a Rust library: see the example in [src/lib.rs](src/lib.rs). `Engine::stream` hands out the audio piece by piece through a callback.
From Python: the package `donglaotts-rs`, see [python/README.md](python/README.md); it also has `lexicon.json`, the built-in voices and voice cloning.

## Measurements
Xeon Silver 4116 (2017, 2.1 GHz, shared virtual machine), 11 Vietnamese sentences, 61.5 s of audio; both runtimes pinned to the same CPU
cores. "×" is seconds of audio per second. This is one old machine with other load on it: measure again on yours.

| q8_0 | Rust | first audio | C++ | first audio | Rust `--batch 11` |
|---|---|---|---|---|---|
| 1 core (first 4 sentences) | 4.4× | 148 ms | 2.2× | 250 ms | - |
| 4 cores | 11.3× | 92 ms | 4.8× | 172 ms | 17.1× |
| 8 cores | 14.9× | 71 ms | 8.2× | 101 ms | 24.8× |

`--threads` is the total (half for the model, half for the decoder); the C++ runtime takes the number for *each* part, so 4 cores
correspond to its `--threads 2`. C++ was built with `-march=native` and without `target_clones`. Peak RAM is about 130 MB with q8_0.
AVX-512 is the default only from Ice Lake / Zen 4 on: on this CPU AVX2 is 10-15% faster (`DTTS_ISA=avx512|avx2|portable` chooses).
Voice encoder (`src/encoder.rs`): the largest error against ONNX is 2e-4 with f32 and 4e-3 with f16 (SNR 108 and 75 dB); a recording of 5 s
takes 1.1 s with 4 threads, 2.2 s with ONNX. Its weights come from the released codec; the Python package converts them to GGUF.

Not measured: speed on ARM, macOS and Windows (ARM has no NEON kernels of its own yet), listening quality (MOS/WER).

## Correctness
```bash
cargo test --release
python3 ../cpp/tools/make_reference.py --voice voice.npy --out ref.gguf      # reference vectors from ONNX
DTTS_TEST_MODEL=student-f32.gguf DTTS_TEST_REF=ref.gguf cargo test --release
```
Against ONNX (f32, teacher-forced, all sentences in one batch): largest latent error 1.0e-4, EOS 4.4e-5, decoder SNR ≥ 123 dB for every way
of cutting the audio into chunks. q8_0: largest latent error 0.64 (C++ runtime: 0.68), decoder ≥ 70 dB. With f32, a seed gives audio of the
same length as the C++ runtime.

## Credits
The idea of a pure-Rust runtime for Vietnamese TTS, the hand-written GEMV kernels and the thread pool that polls briefly before it sleeps come
from [VieNeu-TTS-Rust](https://github.com/vuisme/VieNeu-TTS-Rust) (Apache-2.0); the code here was written for DongLao-TTS.
