[English](../FORMATS.md) | **Tiếng Việt**

# Định dạng và tối ưu cho CPU

| | PyTorch | ONNX | GGUF |
|---|---|---|---|
| repo Hugging Face | `DongLao-TTS-v1` | `DongLao-TTS-v1-onnx` | `DongLao-TTS-v1-{f32,f16,q8_0}-gguf` |
| thư mục cục bộ (`donglaotts download`) | `weights/v1/pytorch/` | `weights/v1/onnx/student/` | `weights/v1/gguf/student/` |
| mô hình | student, teacher | student | student |
| runtime | `pip install "donglaotts[torch]"` | `pip install "donglaotts[onnx]"` (không import PyTorch) | `cpp/` (C++, ggml), không bao giờ cần PyTorch; Python (`[onnx]`) chỉ để tạo phoneme và, với giọng riêng, `VoiceEncoder` |
| encoder giọng | có | có (`encoder.onnx`) | không: `donglaotts.onnx.VoiceEncoder` chỉ tải 3 file (`config.json`, `encoder.onnx`, `encoder.weights`, ~312 MiB) từ repo ONNX và lưu `voice.npy` |
| decoder | có | decoder streaming có trạng thái | decoder streaming với op ggml tự viết (Snake gộp, conv chuyển vị polyphase) |
| xử lý văn bản | sea-g2p (Python) | sea-g2p (Python) | file phoneme, hoặc thư viện C sea-g2p qua `dlopen` |

Tạo file ONNX và GGUF từ một bản PyTorch: `scripts/export_formats.sh weights/v1`
(`donglaotts export-onnx` kiểm tra từng graph với mô hình PyTorch và báo lỗi nếu sai số vượt ngưỡng).

## Những gì đã tối ưu cho CPU (có đo)

Student, 4 luồng, máy x86 dùng chung (RTF nhiễu khoảng ±15%), một câu ~5-6 giây:

- **Backbone**: hệ số attention được gộp vào trọng số q, flow head chạy một bước với điều kiện thời gian là hằng số, KV cache tường minh và graph mỗi khung có shape tĩnh (ONNX `lm_step_fast`). GGUF thêm trọng số f16 / q8_0: bước LM 2,5 → 1,26 → 0,94 ms/khung.
- **Decoder**: streaming nhân quả với trạng thái conv tường minh, nên audio được tạo từng đoạn trong khi backbone vẫn đang sinh; conv chuyển vị được viết lại thành Conv1d polyphase. Trong GGUF dùng op tự viết gộp (Snake với `sin` nhanh, sai số ~1e-7). Đầu ra bằng giải mã một lượt trong 6e-7 (ONNX) / SNR 120 dB (GGUF).
- **Encoder** (giọng mẫu, một lần cho mỗi giọng, nên cache bằng `save_voice`): 0,55 giây cho đoạn 5 giây với 4 luồng, nạp khi cần và giải phóng sau khi dùng. Đã thử và loại: lượng tử hóa int8 động (chậm gấp 3, sai latent 36%), lưu trọng số fp16 (file nhỏ một nửa nhưng ORT gập các phép cast lúc nạp: nạp 1,06 giây và đỉnh RAM 1244 so với 818 MiB; `export_onnx(encoder_fp16=True)` giữ làm tùy chọn khi cần file tải nhỏ), tắt arena của ORT (đỉnh 593 → 395 MiB nhưng 0,55 → 0,93 giây). Encoder **chưa được port sang GGUF**.
- **Bộ nhớ**: trọng số ONNX được map từ file ngoài (các graph backbone dùng chung một file); RSS ổn định 434 MiB. GGUF: 87 MiB (q8_0) đến 178 MiB (f32).

Tốc độ theo sample, theo batch và mất mát chất lượng f16/q8_0 nằm trong model card (template `hf/`, được render vào README của từng repo); tái lập bằng `scripts/bench.py` và `cpp/tools/eval_quality.py`.

Chưa đo: tốc độ trên phần cứng ARM (độ đúng của GGUF mới kiểm tra dưới qemu), hệ điều hành khác, chất lượng f16/q8_0 trên văn bản của bạn.

## Batch trên CPU (ONNX)

`OnnxTTS.synthesize_batch` chạy backbone cho B câu trong một graph (`lm_batch.onnx`: các hàng có độ dài prompt khác nhau được đệm trái và che, hàng nào xong thì rời batch).
Đo với 4 luồng: 18 xRT khi chạy từng câu, 31 xRT ở batch 4, 37 xRT từ batch 16 (RAM 0,9-1,8 GiB). Hai phát hiện:
decoder **không** hưởng lợi từ chiều batch (3-4 ms mỗi khung-hàng khi batch, 0,6-1,2 ms khi từng hàng được graph một hàng giải mã song song trên nhiều luồng), nên được giải mã từng hàng trong thread pool;
backbone bị giới hạn băng thông bộ nhớ (KV cache được sao chép mỗi bước), nên mức tăng chỉ khoảng 2 lần.
Một hàng trong batch bằng kết quả chạy riêng với sai số làm tròn (khoảng 1e-5 mỗi khung); vì lấy mẫu có tính hỗn loạn nên sóng âm lệch dần về cuối câu, tức là một mẫu khác nhưng cùng phân phối.

## Streaming cho batch (PyTorch và ONNX)

`DongLaoTTS.stream_batch` và `OnnxTTS.stream_batch` trả về `(i, piece, last)`: âm thanh của từng câu ngay khi giải mã xong, nên câu ngắn được trả sớm, không chờ câu dài nhất
(độ dài hỗn hợp, B=32 trên GPU: đoạn đầu 27 ms, câu ngắn nhất xong ở 89 ms, câu dài nhất ở 674 ms). `DongLaoTTS.stream` / `OnnxTTS.stream` làm tương tự cho một câu.
Cả hai dùng decoder có trạng thái (`donglaotts.codec.streaming`), kết quả bằng giải mã một lần, nên các đoạn ghép lại bằng `synthesize_batch` (sai lệch khoảng 1e-6; khoảng 1e-3 trên GPU có TF32).
Cách giữ tốc độ: PyTorch giải mã một lần theo lô cho mỗi cửa sổ trên các dòng còn đang nói, dòng kết thúc giữa cửa sổ được giải mã chung với các dòng cùng số khung; ONNX giải mã từng dòng trên các luồng
phụ trong lúc backbone tính khung tiếp theo, nhờ vậy `synthesize_batch` thường cũng nhanh hơn (CPU, 4 luồng, batch 4: 0,37 -> 0,27 s; batch 32: 2,08 -> 1,68 s).
Streaming tốn khoảng 5% thông lượng so với `synthesize_batch` trên GPU (B=128: 0,95 s so với 1,00 s) và không tốn gì trên CPU. Số liệu: `docs/bench/bench_stream_batch.json`.

## Có đáng viết lại bằng Rust để nhanh hơn không?

Không, không phải vì tốc độ. Đo theo từng khung (80 ms audio): runtime C++ q8_0 mất khoảng 0,6-0,9 ms ở backbone và 1,3 ms ở decoder (hai phần chạy chồng nhau trên hai luồng),
tổng khoảng 2,9 ms: RTF 0,036, first audio 19 ms. Thời gian còn lại là băng thông bộ nhớ và phép tính tích chập trong kernel SIMD đã tinh chỉnh tay của ggml; bản Rust
cùng lắm gọi lại hoặc tự viết lại để đạt tốc độ tương đương. Trên GPU rảnh, PyTorch xử lý từng câu một đã nhanh (RTF 0,052 trên RTX 5090; bản C++ trên CPU đạt 0,036-0,043), nên Rust không thay đổi bức tranh này; lợi thế của PyTorch GPU nằm ở batch (731 xRT ở batch 128).
Phần xử lý văn bản (sea-g2p) vốn đã là Rust. Chỗ còn có thể nhanh hơn: decoder nhanh hơn (op gộp của nó chiếm phần lớn nhất), batch ngay trong runtime C++, backend GPU/NPU.
Những lý do khiến Rust đáng làm: phân phối an toàn bộ nhớ, một file nhị phân tĩnh gộp sẵn g2p (không cần `dlopen`), binding WebAssembly/di động.
