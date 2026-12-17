**English** | [Tiếng Việt](vi/FORMATS.md)

# Formats and CPU optimisation

| | PyTorch | ONNX | GGUF |
|---|---|---|---|
| Hugging Face repo | `DongLao-TTS-v1` | `DongLao-TTS-v1-onnx` | `DongLao-TTS-v1-{f32,f16,q8_0}-gguf` |
| local folder (`donglaotts download`) | `weights/v1/pytorch/` | `weights/v1/onnx/student/` | `weights/v1/gguf/student/` |
| models | student, teacher | student | student |
| runtime | `pip install "donglaotts[torch]"` | `pip install "donglaotts[onnx]"` (no PyTorch imported) | `cpp/` (C++, ggml), no PyTorch ever; Python (`[onnx]`) only for phonemes and, for your own voice, `VoiceEncoder` |
| voice encoder | yes | yes (`encoder.onnx`) | no: `donglaotts.onnx.VoiceEncoder` downloads just its 3 files (`config.json`, `encoder.onnx`, `encoder.weights`, ~312 MiB) from the ONNX repo and saves `voice.npy` |
| decoder | yes | stateful streaming decoder | streaming decoder with custom ggml ops (fused Snake, polyphase transposed conv) |
| text front end | sea-g2p (Python) | sea-g2p (Python) | phonemes file, or sea-g2p C library via `dlopen` |

Build the ONNX and GGUF files from a PyTorch release: `scripts/export_formats.sh weights/v1`
(`donglaotts export-onnx` verifies every graph against the PyTorch model and fails above the tolerance).

## What was optimised for CPU (measured)

Student, 4 threads, shared 48-core x86 server (RTF noise about ±15%), one utterance of ~5-6 s:

- **Backbone**: the attention scale is folded into the q weights, the flow head runs one step with a constant time condition, the KV cache is explicit and the per-frame graph has static shapes (ONNX `lm_step_fast`). GGUF adds f16 / q8_0 weights: LM step 2.5 → 1.26 → 0.94 ms/frame.
- **Decoder**: causal streaming with explicit conv states, so audio is produced chunk by chunk while the backbone is still generating; transposed convolutions are rewritten as polyphase Conv1d. In GGUF it uses fused custom ops (Snake with a fast `sin`, ~1e-7 error). Output equals the one-shot decode within 6e-7 (ONNX) / SNR 120 dB (GGUF).
- **Encoder** (voice prompt, once per voice, cache it with `save_voice`): 0.55 s per 5 s clip with 4 threads, loaded lazily and released after use. Tried and rejected: int8 dynamic quantisation (3x slower, latent error 36%), fp16 weight storage (half the file but ORT folds the casts at load: 1.06 s load and 1244 vs 818 MiB peak; `export_onnx(encoder_fp16=True)` keeps it as an option for smaller downloads), disabling the ORT arena (peak 593 → 395 MiB but 0.55 → 0.93 s). The encoder is **not ported to GGUF**.
- **Memory**: ONNX weights are memory-mapped from external files (backbone graphs share one file); steady RSS 434 MiB. GGUF: 87 MiB (q8_0) to 178 MiB (f32).

Per-sample and per-batch speed and the f16/q8_0 quality loss are in the model card (`hf/` templates, rendered into each repo's README); reproduce with `scripts/bench.py` and `cpp/tools/eval_quality.py`.

Not measured: ARM hardware speed (GGUF correctness was checked under qemu), other operating systems, quality of f16/q8_0 on your own text.

## Batch on CPU (ONNX)

`OnnxTTS.synthesize_batch` runs the backbone for B sentences in one graph (`lm_batch.onnx`: rows of different prompt length are left-padded and masked,
finished rows leave the batch). Measured at 4 threads: 18 xRT one sentence at a time, 31 xRT at batch 4, 37 xRT from batch 16 (RAM 0.9-1.8 GiB). Two findings:
the decoder does **not** gain from a batch axis (3-4 ms per frame-row batched, 0.6-1.2 ms when whole rows are decoded by the single-row graph on several threads), so it is
decoded row by row in a thread pool; and the backbone saturates memory bandwidth (the KV cache is copied every step), which caps the gain near 2x.
A batch row equals the single-sentence result up to float rounding (about 1e-5 per frame); because sampling is chaotic the waveforms drift apart later in the sentence,
so a row is a different but equally valid sample of the same distribution.

## Streaming a batch (PyTorch and ONNX)

`DongLaoTTS.stream_batch` and `OnnxTTS.stream_batch` yield `(i, piece, last)`: the audio of every text as soon as it is decoded, so a short text is
returned long before the longest one finishes (mixed lengths, B=32 on a GPU: first piece 27 ms, shortest text done at 89 ms, longest at 674 ms). `DongLaoTTS.stream` / `OnnxTTS.stream` do the same for one text.
Both use the stateful decoder (`donglaotts.codec.streaming`), whose output equals the one-shot decode, so the pieces joined equal `synthesize_batch` (about 1e-6; about 1e-3 on a GPU with TF32 convolutions).
How it stays fast: PyTorch decodes one batched call per window on the rows still speaking, and a row that ends inside a window is decoded together with the rows that ended after
the same number of frames; ONNX decodes each row on worker threads while the backbone computes the next frames, which also made plain `synthesize_batch` faster
(CPU, 4 threads, batch 4: 0.37 -> 0.27 s; batch 32: 2.08 -> 1.68 s). Streaming costs about 5% of `synthesize_batch` throughput on a GPU (B=128: 0.95 s vs 1.00 s) and nothing on CPU.
Numbers: `docs/bench/bench_stream_batch.json`.

## Is a Rust rewrite worth it for speed?

No, not for speed. Measured per frame (80 ms of audio): the C++ q8_0 runtime spends about 0.6-0.9 ms in the backbone and 1.3 ms in the decoder (the two overlap on separate threads),
about 2.9 ms in total: RTF 0.036, first audio in 19 ms. The remaining time is memory bandwidth and convolution arithmetic in ggml's hand-tuned SIMD kernels, which a Rust port would
call or re-implement at best at the same speed. On an idle GPU one request at a time is already fast in PyTorch (RTF 0.052 on an RTX 5090, the C++ CPU build reaches 0.036-0.043), so Rust would not change that picture; the PyTorch GPU advantage is batching (731 xRT at batch 128).
The text front end (sea-g2p) is already Rust. Where speed is still available: a faster decoder (its fused op is the largest share), batching inside the C++ runtime (ONNX already has it), a GPU/NPU backend.
Reasons that do justify Rust: memory-safe distribution, one static binary with g2p linked in (no `dlopen`), WebAssembly/mobile bindings.
