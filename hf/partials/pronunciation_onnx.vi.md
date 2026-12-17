## Sửa phát âm (khi chuyển văn bản thành phoneme bị sai)

Văn bản được đọc thành phoneme bằng [sea-g2p](https://github.com/pnnbao97/sea-g2p) trước khi vào mô hình. Nếu một từ đọc sai (tên riêng, từ viết tắt, từ ngoại ngữ), hãy xem phoneme, sửa lại rồi đưa phoneme đã sửa vào thẳng mô hình; phần còn lại vẫn chạy bình thường.

1. Xem phoneme của câu: `phonemize(...)` trả về chuỗi phoneme.
2. Sửa chuỗi (tự gõ, hoặc lấy kết quả đúng từ sea-g2p: `G2P(lang="vi").convert("...")`).
3. Bọc bằng `Phonemes(...)` rồi đưa vào `synthesize` / `stream` thay cho văn bản. Giá trị `Phonemes` được đọc nguyên văn: không chuẩn hóa, không tách câu, không tự thêm dấu chấm. Mỗi giá trị là một phát ngôn (tối đa khoảng 20 s), nên kết thúc bằng dấu `.`.

```python
from donglaotts import Phonemes, phonemize
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("{{BASE}}-onnx", threads=4)
voice = OnnxTTS.load_voice("giong_cua_toi.npy")

ph = phonemize("Xin chào, đây là DongLao-TTS.")
print(ph)                                               # xem phoneme, tìm từ bị sai
ph = ph.replace("old", "new")                            # sửa phần bị sai (ví dụ trên là minh họa)

wav, info = tts.synthesize(Phonemes(ph), voice, seed=0)  # dùng được cả với stream và synthesize_batch
tts.save("fixed.wav", wav)
```
