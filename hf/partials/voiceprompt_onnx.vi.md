## Tạo voice prompt (giọng mẫu)

**Voice prompt** là đoạn ghi âm mẫu đã được mã hóa; mô hình dùng tối đa **5 giây**, được cắt ở chỗ ngắt nghỉ gần nhất để không bị đứt giữa từ (khoảng im lặng ở đầu file được bỏ). Làm một lần cho mỗi giọng, rồi dùng lại.

- Đoạn ghi âm dài 3-10 giây, **một người nói**, nói ngay từ đầu (không để im lặng dài ở đầu file).
- Thu gần micro, phòng yên tĩnh, không nhạc nền, không vang vọng: nhiễu trong đoạn mẫu sẽ truyền sang giọng tạo ra.
- Định dạng wav, flac, ogg hoặc mp3 đều được.
- Chỉ dùng giọng của người đã đồng ý.

```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx")
voice = tts.encode_voice("giong_cua_toi.wav")          # khoảng 0,55 giây
OnnxTTS.save_voice("giong_cua_toi.npy", voice)         # lần sau: voice = OnnxTTS.load_voice("giong_cua_toi.npy")
```
