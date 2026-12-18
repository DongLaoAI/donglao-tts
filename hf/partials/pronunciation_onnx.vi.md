## Sửa phát âm (từ điển JSON)

Văn bản được đọc thành phoneme bằng [sea-g2p](https://github.com/pnnbao97/sea-g2p) trước khi vào mô hình. Từ nào đọc sai (tên riêng, từ viết tắt, từ ngoại ngữ), hãy ghi cách đọc đúng vào file `lexicon.json`; nó được áp dụng ở **mọi lần chạy** (Python, dòng lệnh, server, giao diện web), không cần sửa code.

```json
{
  "zalo": "da lô",
  "signal": "sig nal",
  "OTP": "/ˈoʊ tˈiː pˈiː/"
}
```

- Giá trị **không có dấu `/`** là chữ thay thế: `zalo` được đọc như `da lô`.
- Giá trị **nằm giữa hai dấu `/`** là phoneme dùng đúng cho từ đó (xem phoneme gốc bằng `donglaotts phonemes "OTP"` rồi sửa).
- Khóa là từ hoặc cụm từ, khớp nguyên từ, không phân biệt hoa thường. Sửa file xong là áp dụng ở câu tiếp theo.
- File là `lexicon.json` trong thư mục đang chạy, hoặc đường dẫn trong biến môi trường `DONGLAOTTS_LEXICON`, hoặc `set_lexicon("đường/dẫn.json")` trong code (`set_lexicon({...})` cũng được), hoặc `--lexicon` của `donglaotts say` / `serve`.

```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx", threads=4)
voice = OnnxTTS.load_voice("my_voice.npy")

# lexicon.json được tự nhận; các từ trong đó được đọc đúng như bạn viết
wav, info = tts.synthesize("Mã OTP của bạn là 123456, vui lòng tải ứng dụng Zalo.", voice, seed=0)
tts.save("fixed.wav", wav)
```

Dòng lệnh: `donglaotts say "Mã OTP ..." --voice me.wav --lexicon lexicon.json`. Giao diện web: **Cấu hình → Từ điển phát âm** (thêm, xóa, lưu vào chính file này). REST: `GET` / `PUT /api/lexicon`.
