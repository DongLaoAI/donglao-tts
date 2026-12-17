## Python API

The `CppTTS` wrapper calls the C library (`libdtts_c.so`, built in the compile step). The snippets below share this setup (assuming `my_voice.npy` from *Create a voice prompt*):
```python
import sys
import numpy as np
import soundfile as sf
sys.path.insert(0, "donglao-tts/cpp/tools")
from dtts_py import CppTTS

MODEL = "model"      # the downloaded folder (snapshot_download in Quick start)
tts = CppTTS(f"{MODEL}/student-{{PRECISION}}.gguf", lib="donglao-tts/cpp/build-native/libdtts_c.so", vocab=f"{MODEL}/phonemes.json")
voice = np.load("my_voice.npy")
```

### 1. One sentence (infer)
```python
wav, info = tts.synthesize("Xin chào, đây là DongLao-TTS.", voice, seed=0)     # float32 numpy
sf.write("hello.wav", wav, tts.sample_rate)                                     # 24 kHz
```

### 2. Many sentences at once (batch)
The C++ runtime handles one sentence at a time; for throughput run several processes in parallel, each loading its own `CppTTS` (how we measured it in Speed).
```python
from multiprocessing import Pool

TEXTS = ["Câu thứ nhất.", "Câu thứ hai dài hơn một chút.", "Câu thứ ba.", "Câu thứ tư."]

def run(args):
    i, text = args
    m = CppTTS(f"{MODEL}/student-{{PRECISION}}.gguf", lib="donglao-tts/cpp/build-native/libdtts_c.so",
               vocab=f"{MODEL}/phonemes.json", lm_threads=1, dec_threads=1)
    wav, _ = m.synthesize(text, np.load("my_voice.npy"), seed=i)
    sf.write(f"batch_{i}.wav", wav, m.sample_rate)

if __name__ == "__main__":
    with Pool(4) as pool:                       # number of processes = CPU cores to use
        pool.map(run, enumerate(TEXTS))
```

### 3. Streaming
```python
pieces = []
for piece in tts.stream("Nghe ngay khi vừa có âm thanh.", voice, seed=0):
    pieces.append(piece)          # replace with: push `piece` (float32, 24 kHz) to the audio device
sf.write("stream.wav", np.concatenate(pieces), tts.sample_rate)
```
Note: the C library calls back as soon as each piece is ready (first piece after about {{FIRST}}), but the Python wrapper currently collects the pieces and returns them afterwards. For real-time playback use the C API with a callback (`cpp/src/dtts_c.h`, usable from C/C++/Rust).

The wrapper needs `pip install "donglaotts[onnx]"` for the text-to-phoneme step (no PyTorch).
