## API Python

Wrapper `CppTTS` gọi thư viện C (`libdtts_c.so`, tạo ở bước biên dịch). Các đoạn dưới dùng chung phần khởi tạo này (giả sử đã có `giong_cua_toi.npy` từ mục *Tạo voice prompt*):
```python
import sys
import numpy as np
import soundfile as sf
sys.path.insert(0, "donglao-tts/cpp/tools")
from dtts_py import CppTTS

MODEL = "model"      # thư mục đã tải về (snapshot_download ở mục Bắt đầu nhanh)
tts = CppTTS(f"{MODEL}/student-{{PRECISION}}.gguf", lib="donglao-tts/cpp/build-native/libdtts_c.so", vocab=f"{MODEL}/phonemes.json")
voice = np.load("giong_cua_toi.npy")
```

### 1. Một câu (infer)
```python
wav, info = tts.synthesize("Xin chào, đây là DongLao-TTS.", voice, seed=0)     # numpy float32
sf.write("hello.wav", wav, tts.sample_rate)                                     # 24 kHz
```

### 2. Nhiều câu một lúc (batch)
Runtime C++ xử lý một câu mỗi lần; để tăng thông lượng, chạy nhiều tiến trình song song, mỗi tiến trình nạp một bản `CppTTS` (cách chúng tôi đo ở mục Tốc độ).
```python
from multiprocessing import Pool

TEXTS = ["Câu thứ nhất.", "Câu thứ hai dài hơn một chút.", "Câu thứ ba.", "Câu thứ tư."]

def run(args):
    i, text = args
    m = CppTTS(f"{MODEL}/student-{{PRECISION}}.gguf", lib="donglao-tts/cpp/build-native/libdtts_c.so",
               vocab=f"{MODEL}/phonemes.json", lm_threads=1, dec_threads=1)
    wav, _ = m.synthesize(text, np.load("giong_cua_toi.npy"), seed=i)
    sf.write(f"batch_{i}.wav", wav, m.sample_rate)

if __name__ == "__main__":
    with Pool(4) as pool:                       # số tiến trình = số lõi CPU muốn dùng
        pool.map(run, enumerate(TEXTS))
```

### 3. Streaming
```python
pieces = []
for piece in tts.stream("Nghe ngay khi vừa có âm thanh.", voice, seed=0):
    pieces.append(piece)          # thay bằng: đẩy `piece` (float32, 24 kHz) vào thiết bị phát
sf.write("stream.wav", np.concatenate(pieces), tts.sample_rate)
```
Lưu ý: thư viện C gọi callback ngay khi có từng đoạn (đoạn đầu sau khoảng {{FIRST}}), nhưng wrapper Python hiện gom các đoạn rồi mới trả về. Cần phát theo thời gian thực: dùng C API với callback (`cpp/src/dtts_c.h`, dùng được từ C/C++/Rust).

Wrapper cần `pip install "donglaotts[onnx]"` cho bước chuyển văn bản thành phoneme (không cần PyTorch).
