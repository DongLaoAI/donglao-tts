## Tốc độ

Đo trên CPU AMD Threadripper 9960X (4 luồng) và GPU NVIDIA RTX 5090.

### Đọc một câu

| Cách chạy | Tạo xong câu | Nhanh gấp | RTF | TTFA | RAM | VRAM |
|---|---|---|---|---|---|---|
| GPU RTX 5090, PyTorch, student | 224 ms | 19,4 | 0,052 | 10 ms | 1,8 GiB | 0,64 GiB |
| GPU RTX 5090, PyTorch, teacher | 1,13 s | 3,6 | 0,279 | 26 ms | 1,8 GiB | 0,91 GiB |
| CPU, PyTorch, student | 591 ms | 7,6 | 0,132 | 38 ms | 2,3 GiB | - |
| CPU, ONNX | 240 ms | 18,2 | 0,055 | 34 ms | 434 MiB | - |
| CPU, GGUF f32 | 194 ms | 23,1 | 0,043 | 28 ms | 178 MiB | - |
| CPU, GGUF f16 | 189 ms | 23,2 | 0,043 | 26 ms | 104 MiB | - |
| CPU, GGUF q8_0 | 161 ms | 27,6 | 0,036 | 19 ms | 87 MiB | - |

### Đọc nhiều câu cùng lúc

Tạo hàng loạt (server bận, làm dữ liệu, đọc sách nói). Số câu mỗi giây tính với câu 4,4 s.

| Cách chạy | Số câu một lượt | Thời gian cả lượt | Câu mỗi giây | Nhanh gấp | RAM | VRAM |
|---|---|---|---|---|---|---|
| GPU RTX 5090, PyTorch | 8 | 334 ms | 24,0 | 126 | 1,8 GiB | 0,61 GiB |
| | 32 | 475 ms | 67,4 | 288 | 1,8 GiB | 0,95 GiB |
| | 128 | 746 ms | 171,5 | 731 | 1,9 GiB | 2,29 GiB |
| CPU, ONNX, 4 luồng | 4 | 588 ms | 6,8 | 31 | 906 MiB | - |
| | 32 | 3,62 s | 8,8 | 38 | 1,3 GiB | - |
| CPU, GGUF q8_0, 4 tiến trình song song | 4 | 6,9 s cho 353 s âm thanh | khoảng 11,7 | 51 | khoảng 0,35 GiB | - |

**Nên chọn:** có GPU và nhiều câu → PyTorch GPU. Từng câu một, không có GPU, hoặc cần nghe ngay → GGUF hoặc ONNX.

<details>
<summary>Thêm số liệu theo từng batch</summary>

| PyTorch GPU student, batch | 1 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|
| Thời gian / câu | 186 ms | 66,7 ms | 41,7 ms | 23,4 ms | 14,8 ms | 8,8 ms | 5,8 ms |
| VRAM đỉnh | 0,55 GiB | 0,59 GiB | 0,61 GiB | 0,73 GiB | 0,95 GiB | 1,40 GiB | 2,29 GiB |

| ONNX CPU, batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Thời gian / câu | 395 ms | 264 ms | 147 ms | 148 ms | 126 ms | 113 ms | 113 ms |
| RAM | 722 MiB | 793 MiB | 906 MiB | 1,0 GiB | 1,1 GiB | 1,3 GiB | 1,8 GiB |

</details>
