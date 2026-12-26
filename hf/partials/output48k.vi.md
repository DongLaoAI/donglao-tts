## Âm thanh 48 kHz (tùy chọn)

Mô hình tạo giọng nói **24 kHz**, và đây là đầu ra mặc định. Nếu cần **48 kHz**, bật thêm bước mở rộng băng thông bằng [DongLao-AudioSR](https://huggingface.co/DongLao/DongLao-AudioSR-v1-onnx) (ONNX, chạy trên CPU, không cần PyTorch; tải khoảng 52 MB ở lần dùng đầu tiên):

```bash
pip install "donglaotts[sr]"                    # thêm onnxruntime + scipy
donglaotts say "Xin chào các bạn." --voice bich-tinh --sample-rate 48000 --out hello_48k.wav
```
```python
from donglaotts.superres import AudioSR

sr_model = AudioSR.from_pretrained("DongLao/DongLao-AudioSR-v1-onnx")   # tải mô hình một lần
wav48 = sr_model.upsample(wav, 24000)                                    # wav: float32 24 kHz ở trên -> float32 48 kHz
```
Trong giao diện web (`donglaotts serve`) chọn **Tần số lấy mẫu: 48 kHz**; với REST thêm `sample_rate=48000` vào `POST /api/tts`. Bỏ qua tùy chọn này thì đầu ra vẫn là 24 kHz. Phần băng tần cao do mô hình AudioSR tạo thêm, chưa có thử nghiệm nghe chính thức (xem thẻ của [DongLao-AudioSR](https://huggingface.co/DongLao/DongLao-AudioSR-v1-onnx)).

