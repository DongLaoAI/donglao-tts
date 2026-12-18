[Tiếng Việt](README.md) | **English**

# DongLao-TTS C++ runtime (ggml / GGUF)

CPU inference of the **student** without Python or ONNX Runtime: 6-layer backbone + 1-step flow head + streaming decoder.
The only runtime dependency besides ggml (vendored in `third_party/ggml`) is the text front end (sea-g2p), loaded with `dlopen`
when you pass text instead of phonemes.

## Build
```bash
cd cpp && tools/build.sh native        # or: x86-avx2 | x86-baseline | arm64 | arm64-dotprod   -> build-<name>/
```
CPU-only ggml, llamafile (tinyBLAS) on, OpenMP off, own thread pool. ARM was verified for correctness under qemu only; ARM speed is not measured.

## Models (`weights/v1/gguf/student/`; on Hugging Face one repo per precision: `DongLao/DongLao-TTS-v1-f32-gguf`, `-f16-gguf`, `-q8_0-gguf`; `donglaotts download DongLao/DongLao-TTS-v1 --formats f16-gguf`)
| file | size | LM / head / decoder precision |
|---|---|---|
| `student-f32.gguf` | 152 MiB | f32 |
| `student-f16.gguf` | 77 MiB | f16 |
| `student-q8_0.gguf` | 60 MiB | LM q8_0, flow head f16, decoder f16 |

Make your own: `python3 tools/convert_gguf.py --models ../weights/v1/onnx/student --out m.gguf --lm-type f16 --dec-type f16`
(needs `pip install onnx gguf numpy`; `--override REGEX=TYPE` for per-tensor control).
The GGUF is converted from the verified ONNX export (`donglaotts export-onnx`), so the checkpoint, EMA and folded constants are the same.

## Run
```bash
python3 tools/phonemize.py texts.txt > lines.txt                      # one text per line -> "phonemes<TAB>seed" (needs donglaotts + sea-g2p)
build-native/dtts_cli --model ../weights/v1/gguf/student/student-f16.gguf --voice voice.npy \
                      --phonemes-file lines.txt --out-dir out --threads 4
```
`voice.npy` = `[frames, 64]` float32 voice prompt. Make it once per voice (the encoder is **not** ported to C++):
```python
# no PyTorch: downloads only the 3 encoder files (~312 MiB) of the ONNX repo; or point it at a local folder
from donglaotts.onnx import VoiceEncoder
enc = VoiceEncoder.from_pretrained("DongLao/DongLao-TTS-v1-onnx")
VoiceEncoder.save_voice("voice.npy", enc.encode("ref.wav"))
# built-in voices need no encoder at all: np.save("voice.npy", donglaotts.voices.load_builtin("bich-tinh"))
```
With the sea-g2p C library: `dtts_cli ... --text "Xin chào" --g2p-lib libsea_g2p_rs.so --g2p-dict sea_g2p.bin`
(see `third_party/sea_g2p/README.md`; the dictionary is 63 MB, larger than the TTS weights).
Stable C API: `src/dtts_c.h` (Python wrapper `tools/dtts_py.py`).

## Measured (`scripts/bench.py`, shared 48-core x86 server, 4 threads, 4.4 s average utterance; about ±15%)
| model | latency | RTF | first audio | LM ms/frame | decoder ms/frame | RSS |
|---|---|---|---|---|---|---|
| f32 | 194 ms | 0.043 | 28 ms | 2.5 | - | 178 MiB |
| f16 | 189 ms | 0.043 | 26 ms | 0.89 | 1.33 | 104 MiB |
| q8_0 | 161 ms | 0.036 | 19 ms | 0.56 | 1.35 | 87 MiB |

Throughput with several processes (4 CPU threads in total): q8_0 24.8 / 40.6 / 51.3 seconds of audio per second for 1 / 2 / 4 processes.
f16 and q8_0 quality loss: see the model card (each GGUF repo's model card); `tools/eval_quality.py` reproduces it.

Correctness vs the ONNX reference (f32, teacher-forced, `tools/make_reference.py` + `ctest`): latent max|err| 4.3e-5, EOS 7.2e-5,
decoder SNR 120 dB, EOS frame identical in 3/3 cases. q8_0 quantises activations too (per-step error 1–5%); free-running latents drift,
so judge quality with WER/MOS, not latent error.

## Tests
`build-native/test_fastmath`; parity (needs `m.gguf` and `ref.gguf` from `tools/make_reference.py --voice voice.npy --out ref.gguf`):
`build-native/test_lm m.gguf ref.gguf 4 f32 1 1e-4`, `build-native/test_dec m.gguf ref.gguf 4 4 1 1e-5`.

ggml is vendored in `third_party/ggml` of the git repository (not in the PyPI sdist). Upstream: ggml-org/ggml, commit d314a447.
