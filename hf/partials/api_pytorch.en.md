## Python API

Four ways to use it, each a script you can run as is (assuming `my_voice.npy` from *Create a voice prompt*).

### 1. One sentence or a paragraph (infer)
```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}", device="cuda")     # "cpu" without a GPU; variant="teacher": best quality
voice = DongLaoTTS.load_voice("my_voice.npy")

out = tts.synthesize("Xin chào, đây là DongLao-TTS.", voice, seed=0)    # long text is split into sentences automatically
out.save("hello.wav")                                                  # or out.audio: float32 numpy, 24 kHz
print(f"{out.duration:.2f} s")
```

### 2. Many sentences at once (batch)
For GPUs and bulk synthesis (datasets, servers). Each text is one utterance, so keep it under about 20 s.
```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}", device="cuda")
voice = DongLaoTTS.load_voice("my_voice.npy")                 # one voice for all; or pass a list with one voice per text

texts = ["Câu thứ nhất.", "Câu thứ hai dài hơn một chút.", "Câu thứ ba."]
for i, out in enumerate(tts.synthesize_batch(texts, voice, seed=0)):
    out.save(f"batch_{i}.wav")
```

### 3. Streaming (one sentence)
Receive the audio piece by piece as soon as it is generated, without waiting for the end of the sentence. The pieces joined equal the result of `synthesize`.
```python
import numpy as np
import soundfile as sf
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}", device="cuda")
voice = DongLaoTTS.load_voice("my_voice.npy")

pieces = []
for piece in tts.stream("Nghe ngay khi vừa có âm thanh. Câu sau nối tiếp câu trước.", voice, seed=0):
    pieces.append(piece)          # replace with: push `piece` (float32, 24 kHz) to the audio device or a websocket
sf.write("stream.wav", np.concatenate(pieces), 24000)
```

### 4. Batch + streaming
Many sentences at once, with the audio of each sentence delivered as soon as it exists. A short sentence finishes early and is returned at once, without waiting for the longest one.
```python
import numpy as np
import soundfile as sf
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}", device="cuda")
voice = DongLaoTTS.load_voice("my_voice.npy")

texts = ["Vâng.", "Hôm nay trời đẹp, chúng ta cùng đi dạo công viên nhé.", "Cảm ơn quý khách đã gọi đến tổng đài."]
pieces = [[] for _ in texts]
for i, piece, last in tts.stream_batch(texts, voice, seed=0):    # i: which text; last=True: the final piece of that text
    pieces[i].append(piece)
    if last:
        sf.write(f"batch_{i}.wav", np.concatenate(pieces[i]), 24000)    # text i is done: save / play it now
```

### REST API (server)
`donglaotts serve --weights {{BASE}}` (add `--api-key KEY` to require authentication):
```python
import requests
url, H = "http://localhost:8000", {"Authorization": "Bearer KEY"}      # drop H if you did not set --api-key
requests.post(f"{url}/api/voices", data={"name": "me"}, files={"file": open("my_voice.wav", "rb")}, headers=H)   # save the voice once
r = requests.post(f"{url}/api/tts", data={"text": "Xin chào các bạn", "voice": "me"}, headers=H, timeout=120)
open("hello.wav", "wb").write(r.content)
```
An OpenAI-compatible endpoint is also available (`POST /v1/audio/speech`). Details: https://github.com/DongLaoAI/donglao-tts/blob/main/docs/API.md

REST `/api/tts` also takes `lang` (auto | vi | en), `speed` (0.5–2), `pitch` (±12 semitones), `volume` (0–2): the last three act on the audio after synthesis, so large changes sound processed.

Common parameters: `seed` (fix it to repeat a result), `temperature` (variability), `cfg`, `max_seconds`; when streaming: `chunk_frames` (80 ms frames per piece), `first_frames` (frames in the first piece).
