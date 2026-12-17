## Chọn bản nào?

| Bạn có | Dùng repo | Dung lượng |
|---|---|---|
| **GPU**, hoặc cần chất lượng cao nhất, hoặc chạy server | [{{BASE}}](https://huggingface.co/{{BASE}}) (PyTorch) | 1,8 GiB |
| Chỉ **CPU**, dùng Python, không muốn cài PyTorch | [{{BASE}}-onnx](https://huggingface.co/{{BASE}}-onnx) (ONNX) | 464 MiB |
| Chỉ **CPU**, dùng C++ hoặc cần nhẹ nhất | [{{BASE}}-f16-gguf](https://huggingface.co/{{BASE}}-f16-gguf) (GGUF f16, khuyến nghị) | 77 MiB |
| Cần nhỏ và nhanh hơn nữa | [{{BASE}}-q8_0-gguf](https://huggingface.co/{{BASE}}-q8_0-gguf) (GGUF q8_0) | 60 MiB |
| Cần độ chính xác tham chiếu | [{{BASE}}-f32-gguf](https://huggingface.co/{{BASE}}-f32-gguf) (GGUF f32) | 152 MiB |

Mỗi repo tự chứa đủ file: dùng định dạng nào chỉ tải định dạng đó (ví dụ GGUF và ONNX không kéo PyTorch). Tải nhiều bản cùng lúc: `donglaotts download {{BASE}} --formats pytorch,onnx,f16-gguf`.
