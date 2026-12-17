## Tạo voice prompt (giọng mẫu)

**Voice prompt** là đoạn ghi âm mẫu đã được mã hóa; mô hình dùng tối đa **5 giây**, được cắt ở chỗ ngắt nghỉ gần nhất để không bị đứt giữa từ (khoảng im lặng ở đầu file được bỏ). Làm một lần cho mỗi giọng, rồi dùng lại.

- Đoạn ghi âm dài 3-10 giây, **một người nói**, nói ngay từ đầu (không để im lặng dài ở đầu file).
- Thu gần micro, phòng yên tĩnh, không nhạc nền, không vang vọng: nhiễu trong đoạn mẫu sẽ truyền sang giọng tạo ra.
- Định dạng wav, flac, ogg hoặc mp3 đều được.
- Chỉ dùng giọng của người đã đồng ý.

```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}")
voice = tts.encode_voice("giong_cua_toi.wav")
DongLaoTTS.save_voice("giong_cua_toi.npy", voice)      # lần sau: voice = DongLaoTTS.load_voice("giong_cua_toi.npy")
```
Dòng lệnh: `donglaotts say "Xin chào" --voice giong_cua_toi.wav --save-voice giong_cua_toi.npy`. Web UI / REST: tải đoạn ghi âm lên mục *Voices* (hoặc `POST /api/voices`) để lưu giọng theo tên.
