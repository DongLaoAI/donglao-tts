# donglaotts-rs

[DongLao-TTS](https://github.com/DongLaoAI/donglao-tts) (Vietnamese + English text-to-speech) on the CPU with the Rust runtime. No PyTorch, no
ONNX Runtime, nothing to compile: the student model runs from its GGUF file inside a small extension module.

```bash
pip install donglaotts-rs        # Linux x86-64, Python >= 3.10
```

```python
from donglaotts_rs import RustTTS

tts = RustTTS.from_pretrained()                    # f16 model, 77 MiB, downloaded once; or precision="q8_0"
tts.synthesize("Xin chào các bạn.", "bich-tinh").save("hello.wav")

for piece in tts.stream("Hôm nay trời đẹp lắm. Chúng ta đi dạo nhé!"):    # float32 numpy, 24 kHz
    ...                                            # play or send it while the rest is being spoken

tts.synthesize_batch(["Câu thứ nhất.", "Câu thứ hai."], batch_size=8)     # more audio per second
```

- **Model**: `RustTTS("student-q8_0.gguf", threads=4)` loads a file you already have.
- **Voice**: the id of a built-in voice (`donglaotts voices` lists them), a `.npy` file, or a `[frames, 64]` array. For your own voice, encode
  a recording once with `donglaotts.onnx.VoiceEncoder` (`pip install "donglaotts[onnx]"`), then pass the array.
- **Text** is read by the `donglaotts` package: numbers and dates are spoken out, long text is split into sentences with pauses
  (`pause_ms`, `pauses`), and the pronunciation dictionary (`lexicon.json`) applies. A `Phonemes` value is spoken as it is.
- **Threads**: `threads` is the total. Calls from several Python threads are safe and share them; the GIL is released.

`synthesize` returns an object with `audio`, `sample_rate`, `duration`, `eos_fired` and `save(path)`. The same `seed` gives the same audio.

Speed, accuracy and what was not measured: [Rust runtime](https://github.com/DongLaoAI/donglao-tts/blob/main/rust/README.en.md).

## Build from source
```bash
pip install ./rust/python                                  # needs Rust >= 1.89
DTTS_TEST_MODEL=student-f32.gguf pytest rust/python/tests   # without the variable, the tests that speak are skipped
```
