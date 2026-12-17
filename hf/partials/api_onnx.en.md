## Python API

Four ways to use it, each a script you can run as is (assuming `my_voice.npy` from *Create a voice prompt*).

### 1. One sentence or a paragraph (infer)
```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx", threads=4)       # threads: CPU threads
voice = OnnxTTS.load_voice("my_voice.npy")

wav, info = tts.synthesize("Xin chào, đây là DongLao-TTS.", voice, seed=0)   # one utterance, at most 20 s
tts.save("hello.wav", wav)                                                  # wav: float32 numpy, 24 kHz

long_wav = tts.synthesize_long("Một đoạn văn dài. Gồm nhiều câu. Được tự tách ra.", voice)   # long text
tts.save("long.wav", long_wav)
```

### 2. Many sentences at once (batch)
About 2x faster from 4 sentences up; for 1-2 sentences use `synthesize`. Text i uses `seed + i`.
```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx", threads=4)
voice = OnnxTTS.load_voice("my_voice.npy")                     # one voice for all; or pass a list with one voice per text

texts = ["Câu thứ nhất.", "Câu thứ hai dài hơn một chút.", "Câu thứ ba.", "Câu thứ tư."]
for i, (wav, info) in enumerate(tts.synthesize_batch(texts, voice, seed=0)):
    tts.save(f"batch_{i}.wav", wav)
```

### 3. Streaming (one sentence)
Receive audio piece by piece as soon as it is decoded (first piece after about 34 ms); the pieces joined equal the result of `synthesize`.
```python
import numpy as np
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx", threads=4)
voice = OnnxTTS.load_voice("my_voice.npy")

pieces = []
for piece in tts.stream_long("Nghe ngay khi vừa có âm thanh. Câu sau nối tiếp câu trước.", voice):
    pieces.append(piece)          # replace with: push `piece` (float32, 24 kHz) to the audio device or a websocket
tts.save("stream.wav", np.concatenate(pieces))
```
`stream_long` splits sentences itself; for one short sentence use `tts.stream(text, voice)`.

### 4. Batch + streaming
Many sentences at once, with the audio of each sentence delivered as soon as it exists. A short sentence finishes early and is returned at once, without waiting for the longest one; decoding runs in parallel with generation, so there is no throughput cost.
```python
import numpy as np
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx", threads=4)
voice = OnnxTTS.load_voice("my_voice.npy")

texts = ["Vâng.", "Hôm nay trời đẹp, chúng ta cùng đi dạo công viên nhé.", "Cảm ơn quý khách đã gọi đến tổng đài."]
pieces = [[] for _ in texts]
for i, piece, last in tts.stream_batch(texts, voice, seed=0):    # i: which text; last=True: the final piece of that text
    pieces[i].append(piece)
    if last:
        tts.save(f"batch_{i}.wav", np.concatenate(pieces[i]))    # text i is done: save / play it now
```

Common parameters: `seed`, `temp`, `max_sec`, `chunk_frames` (80 ms frames per piece when streaming). Note: batch needs `lm_batch.onnx` in the repo.
