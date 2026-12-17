## API Python

Bốn cách dùng, mỗi cách một đoạn script chạy được ngay (giả sử đã có `giong_cua_toi.npy` từ mục *Tạo voice prompt*).

### 1. Một câu hoặc một đoạn văn (infer)
```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx", threads=4)       # threads: số luồng CPU
voice = OnnxTTS.load_voice("giong_cua_toi.npy")

wav, info = tts.synthesize("Xin chào, đây là DongLao-TTS.", voice, seed=0)   # một phát ngôn, tối đa 20 s
tts.save("hello.wav", wav)                                                  # wav: numpy float32, 24 kHz

long_wav = tts.synthesize_long("Một đoạn văn dài. Gồm nhiều câu. Được tự tách ra.", voice)   # văn bản dài
tts.save("long.wav", long_wav)
```

### 2. Nhiều câu một lúc (batch)
Nhanh hơn khoảng 2 lần khi từ 4 câu trở lên; với 1-2 câu hãy dùng `synthesize`. Câu thứ i dùng `seed + i`.
```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx", threads=4)
voice = OnnxTTS.load_voice("giong_cua_toi.npy")                # một giọng cho tất cả; hoặc truyền list giọng, mỗi câu một giọng

texts = ["Câu thứ nhất.", "Câu thứ hai dài hơn một chút.", "Câu thứ ba.", "Câu thứ tư."]
for i, (wav, info) in enumerate(tts.synthesize_batch(texts, voice, seed=0)):
    tts.save(f"batch_{i}.wav", wav)
```

### 3. Streaming (một câu)
Nhận từng đoạn âm thanh ngay khi vừa giải mã xong (đoạn đầu sau khoảng 34 ms); ghép lại bằng đúng kết quả của `synthesize`.
```python
import numpy as np
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx", threads=4)
voice = OnnxTTS.load_voice("giong_cua_toi.npy")

pieces = []
for piece in tts.stream_long("Nghe ngay khi vừa có âm thanh. Câu sau nối tiếp câu trước.", voice):
    pieces.append(piece)          # thay bằng: đẩy `piece` (float32, 24 kHz) vào thiết bị phát hoặc websocket
tts.save("stream.wav", np.concatenate(pieces))
```
`stream_long` tự tách câu; một câu ngắn thì dùng `tts.stream(text, voice)`.

### 4. Batch + streaming
Nhiều câu cùng lúc và nhận âm thanh của từng câu ngay khi có. Câu ngắn xong sớm thì trả luôn, không chờ câu dài nhất; giải mã âm thanh chạy song song với việc sinh nên không mất thông lượng.
```python
import numpy as np
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx", threads=4)
voice = OnnxTTS.load_voice("giong_cua_toi.npy")

texts = ["Vâng.", "Hôm nay trời đẹp, chúng ta cùng đi dạo công viên nhé.", "Cảm ơn quý khách đã gọi đến tổng đài."]
pieces = [[] for _ in texts]
for i, piece, last in tts.stream_batch(texts, voice, seed=0):    # i: câu nào; last=True: đoạn cuối của câu đó
    pieces[i].append(piece)
    if last:
        tts.save(f"batch_{i}.wav", np.concatenate(pieces[i]))    # câu i đã xong: lưu/phát ngay
```

Tham số hay dùng: `seed`, `temp`, `max_sec`, `chunk_frames` (số khung 80 ms mỗi đoạn khi streaming). Lưu ý: batch cần tệp `lm_batch.onnx` trong repo.
