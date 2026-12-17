## API Python

Bốn cách dùng, mỗi cách một đoạn script chạy được ngay (giả sử đã có `giong_cua_toi.npy` từ mục *Tạo voice prompt*).

### 1. Một câu hoặc một đoạn văn (infer)
```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}", device="cuda")     # "cpu" nếu không có GPU; variant="teacher": chất lượng cao nhất
voice = DongLaoTTS.load_voice("giong_cua_toi.npy")

out = tts.synthesize("Xin chào, đây là DongLao-TTS.", voice, seed=0)    # văn bản dài tự tách câu
out.save("hello.wav")                                                  # hoặc out.audio: numpy float32, 24 kHz
print(f"{out.duration:.2f} s")
```

### 2. Nhiều câu một lúc (batch)
Dành cho GPU, khi cần tổng hợp hàng loạt (làm dữ liệu, server). Mỗi câu là một phát ngôn, nên dưới khoảng 20 s.
```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}", device="cuda")
voice = DongLaoTTS.load_voice("giong_cua_toi.npy")            # một giọng cho tất cả; hoặc truyền list giọng, mỗi câu một giọng

texts = ["Câu thứ nhất.", "Câu thứ hai dài hơn một chút.", "Câu thứ ba."]
for i, out in enumerate(tts.synthesize_batch(texts, voice, seed=0)):
    out.save(f"batch_{i}.wav")
```

### 3. Streaming (một câu)
Nhận âm thanh từng đoạn ngay khi sinh xong, không phải chờ hết câu. Ghép các đoạn lại bằng kết quả của `synthesize`.
```python
import numpy as np
import soundfile as sf
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}", device="cuda")
voice = DongLaoTTS.load_voice("giong_cua_toi.npy")

pieces = []
for piece in tts.stream("Nghe ngay khi vừa có âm thanh. Câu sau nối tiếp câu trước.", voice, seed=0):
    pieces.append(piece)          # thay bằng: đẩy `piece` (float32, 24 kHz) vào thiết bị phát hoặc websocket
sf.write("stream.wav", np.concatenate(pieces), 24000)
```

### 4. Batch + streaming
Nhiều câu cùng lúc và nhận âm thanh của từng câu ngay khi có. Câu ngắn xong sớm thì trả luôn, không chờ câu dài nhất.
```python
import numpy as np
import soundfile as sf
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}", device="cuda")
voice = DongLaoTTS.load_voice("giong_cua_toi.npy")

texts = ["Vâng.", "Hôm nay trời đẹp, chúng ta cùng đi dạo công viên nhé.", "Cảm ơn quý khách đã gọi đến tổng đài."]
pieces = [[] for _ in texts]
for i, piece, last in tts.stream_batch(texts, voice, seed=0):    # i: câu nào; last=True: đoạn cuối của câu đó
    pieces[i].append(piece)
    if last:
        sf.write(f"batch_{i}.wav", np.concatenate(pieces[i]), 24000)    # câu i đã xong: lưu/phát ngay
```

### REST API (server)
`donglaotts serve --weights {{BASE}}` (thêm `--api-key KEY` để bật xác thực):
```python
import requests
url, H = "http://localhost:8000", {"Authorization": "Bearer KEY"}      # bỏ H nếu không đặt --api-key
requests.post(f"{url}/api/voices", data={"name": "me"}, files={"file": open("giong_cua_toi.wav", "rb")}, headers=H)   # lưu giọng một lần
r = requests.post(f"{url}/api/tts", data={"text": "Xin chào các bạn", "voice": "me"}, headers=H, timeout=120)
open("hello.wav", "wb").write(r.content)
```
Có cả endpoint tương thích OpenAI (`POST /v1/audio/speech`). Chi tiết: https://github.com/DongLaoAI/donglao-tts/blob/main/docs/vi/API.md

REST `/api/tts` nhận thêm `lang` (auto | vi | en), `speed` (0,5–2), `pitch` (±12 bán cung), `volume` (0–2): ba tham số sau xử lý trên âm thanh sau khi tạo, thay đổi lớn sẽ nghe kém tự nhiên.

Tham số hay dùng: `seed` (cố định để lặp lại kết quả), `temperature` (độ biến thiên), `cfg`, `max_seconds`; khi streaming: `chunk_frames` (số khung 80 ms mỗi đoạn), `first_frames` (số khung của đoạn đầu).
