## Nên dùng bản nào?

| Bạn có | Dùng | Dung lượng |
|---|---|---|
| **GPU**, hoặc cần teacher | [{{BASE}}](https://huggingface.co/{{BASE}}) (PyTorch) | {{SIZE_PT}} |
| **CPU**, Python, không dùng PyTorch | [{{BASE}}-onnx](https://huggingface.co/{{BASE}}-onnx) (ONNX) | {{SIZE_ONNX}} |
| **CPU**, C++ hoặc Rust | [{{BASE}}-f16-gguf](https://huggingface.co/{{BASE}}-f16-gguf) (GGUF f16) | {{SIZE_F16}} |
| Nhỏ hơn | [{{BASE}}-q8_0-gguf](https://huggingface.co/{{BASE}}-q8_0-gguf) (GGUF q8_0) | {{SIZE_Q8}} |
| Độ chính xác tham chiếu | [{{BASE}}-f32-gguf](https://huggingface.co/{{BASE}}-f32-gguf) (GGUF f32) | {{SIZE_F32}} |
