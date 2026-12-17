## Tạo voice prompt (giọng mẫu)

**Voice prompt** là đoạn ghi âm mẫu đã được mã hóa; mô hình dùng tối đa **5 giây**, được cắt ở chỗ ngắt nghỉ gần nhất để không bị đứt giữa từ (khoảng im lặng ở đầu file được bỏ). Làm một lần cho mỗi giọng, rồi dùng lại.

- Đoạn ghi âm dài 3-10 giây, **một người nói**, nói ngay từ đầu (không để im lặng dài ở đầu file).
- Thu gần micro, phòng yên tĩnh, không nhạc nền, không vang vọng: nhiễu trong đoạn mẫu sẽ truyền sang giọng tạo ra.
- Định dạng wav, flac, ogg hoặc mp3 đều được.
- Chỉ dùng giọng của người đã đồng ý.

Encoder giọng **không** nằm trong file GGUF. `VoiceEncoder` chỉ tải **3 file encoder ONNX** (khoảng 312 MiB, không phải cả repo ONNX) và không cần PyTorch (`pip install "donglaotts[onnx]"`):
```python
from donglaotts.onnx import VoiceEncoder

enc = VoiceEncoder.from_pretrained("{{BASE}}-onnx")          # chỉ tải config.json, encoder.onnx, encoder.weights
voice = enc.encode("giong_cua_toi.wav")                      # numpy [số khung, 64], khoảng 0,55 giây
VoiceEncoder.save_voice("voice.npy", voice)                  # lần sau: voice = np.load("voice.npy")
```
File `voice.npy` dùng được cho `dtts_cli` và API Python bên dưới.
