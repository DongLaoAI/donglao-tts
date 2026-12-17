## Speed

Measured on an AMD Threadripper 9960X CPU (4 threads) and an NVIDIA RTX 5090 GPU, reading sentences of about 4.4 s; measured on a quiet machine, about ±15% noise; a busy machine can be about 20% slower. Your machine may be faster or slower.
**N times faster than real time** means one minute of speech takes only 60/N seconds to generate (N = 20: 3 s). **First sound** is the wait before you hear the first audio when streaming.
RTF = 1 / N (processing time divided by audio time; lower is faster).

### One sentence

| How you run it | Sentence ready in | Times faster | RTF | First sound | RAM | VRAM |
|---|---|---|---|---|---|---|
| GPU RTX 5090, PyTorch, student | 224 ms | 19.4 | 0.052 | - | 1.8 GiB | 0.64 GiB |
| GPU RTX 5090, PyTorch, teacher | 1.13 s | 3.6 | 0.279 | - | 1.8 GiB | 0.91 GiB |
| CPU, PyTorch, student | 591 ms | 7.6 | 0.132 | - | 2.3 GiB | - |
| CPU, ONNX | 240 ms | 18.2 | 0.055 | 34 ms | 434 MiB | - |
| CPU, GGUF f32 | 194 ms | 23.1 | 0.043 | 28 ms | 178 MiB | - |
| CPU, GGUF f16 | 189 ms | 23.2 | 0.043 | 26 ms | 104 MiB | - |
| CPU, GGUF q8_0 | 161 ms | 27.6 | 0.036 | 19 ms | 87 MiB | - |

Everything is faster than real time. GGUF is the lightest and gives the earliest first sound, which suits weak machines or embedding in an app. The PyTorch API returns the whole sentence at once, so it has no "first sound".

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

PyTorch CPU (4 threads) batch 1 / 4 / 8 / 16: 8.2 / 15.4 / 17.5 / 18.4x real time. Teacher on GPU batch 1 / 16 / 64: 3.6 / 38.5 / 128x, peak VRAM 0.90 / 1.9 / 5.2 GiB.
GGUF with several processes (4 threads in total), 1 / 2 / 4 processes: f32 19 / 26 / 36, f16 23 / 34 / 47, q8_0 25 / 41 / 51x real time.
Reproduce with `scripts/bench.py` (raw results: `docs/bench/`).
</details>
