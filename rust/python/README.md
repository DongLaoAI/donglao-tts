# donglaotts-rs

[DongLao-TTS](https://github.com/DongLaoAI/donglao-tts) (Vietnamese + English text-to-speech) on the CPU with the Rust runtime. No PyTorch, no
ONNX Runtime, nothing to compile: the student model runs from its GGUF file inside a small extension module.

```bash
pip install donglaotts-rs        # Python >= 3.10
```

```python
from donglaotts_rs import RustTTS

tts = RustTTS.from_pretrained()  # f16 model, 77 MiB, downloaded once; or precision="q8_0"
tts.synthesize("Xin chào các bạn.", "bich-tinh").save("hello.wav")

for piece in tts.stream("Hôm nay trời đẹp lắm. Chúng ta đi dạo nhé!"):  # float32 numpy, 24 kHz
    ...  # play or send it while the rest is being spoken

me = tts.clone_voice("me.wav")  # 3-5 s of clean speech
tts.synthesize("Đây là giọng của tôi.", me).save("clone.wav")

tts.synthesize_batch(["Câu thứ nhất.", "Câu thứ hai."], batch_size=8)  # more audio per second
```

- **Model**: `RustTTS("student-q8_0.gguf", threads=4)` loads a file you already have.
- **Voice**: the id of a built-in voice (`donglaotts voices` lists them), a `.npy` file, or a `[frames, 64]` array.
- **Your own voice**: `clone_voice` takes a wav, flac, ogg or mp3 file, or an array and its sample rate. The first call downloads the released
  codec (374 MB) and keeps the encoder (164 MB). Do it once per voice and store the result: `donglaotts_rs.save_voice("me.npy", me)`.
  `VoiceEncoder.from_pretrained()` stays loaded for many recordings. Clone only voices whose owner has agreed to it, and say that the
  audio is synthetic.
- **Text** is read by the `donglaotts` package: numbers and dates are spoken out, long text is split into sentences with pauses
  (`pause_ms`, `pauses`), and the pronunciation dictionary (`lexicon.json`) applies. A `Phonemes` value is spoken as it is.
- **Threads**: `threads` is the total. Calls from several Python threads are safe and share them; the GIL is released.

`synthesize` returns an object with `audio`, `sample_rate`, `duration`, `eos_fired` and `save(path)`. The same `seed` gives the same audio.

Speed, accuracy and what was not measured: [Rust runtime](https://github.com/DongLaoAI/donglao-tts/blob/main/rust/README.en.md).

## Platforms
Wheels: Linux x86-64 and ARM64 (glibc), Windows x86-64, macOS on Apple silicon and Intel. x86-64 uses AVX2 or AVX-512 when the CPU has them;
ARM has no kernels of its own yet and is slower than it could be. Elsewhere pip compiles the source package, which needs Rust; `sea-g2p`, which
reads the text, must also be available there. `python tests/speed.py` prints the speed of your machine.

## Build from source
```bash
pip install ./rust/python                                  # needs Rust >= 1.89
DTTS_TEST_MODEL=student-f32.gguf DTTS_TEST_ENCODER=1 pytest rust/python/tests   # without them, speaking and cloning are skipped
```
