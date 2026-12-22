**Tiếng Việt** | [English](README.en.md)

# Runtime Rust của DongLao-TTS (GGUF, CPU)

Chạy **student** trên CPU bằng một file thực thi duy nhất: không cần Python, ONNX Runtime, ggml, cmake hay `dlopen`. Dùng lại nguyên các
file GGUF và `voice.npy` của [runtime C++](../cpp/README.md); phần xử lý văn bản (sea-g2p, cũng viết bằng Rust) được biên dịch thẳng vào.

- **Streaming**: decoder chạy song song với mô hình, audio đầu tiên có ngay sau khung thứ nhất.
- **Gộp nhiều câu** (`--batch N`, `Engine::synthesize_batch`): các câu dùng chung mỗi lượt đọc trọng số, câu nào xong thì câu kế tiếp vào thay.
- Kernel SIMD viết tay cho AVX2 và AVX-512, chọn lúc chạy; CPU khác dùng bản portable.

## Build
```bash
cd rust && cargo build --release                 # -> target/release/dtts   (Rust >= 1.89)
cargo build --release --no-default-features      # chỉ nhận phoneme, dependency duy nhất là memmap2
```

## Chạy
```bash
target/release/dtts --model student-q8_0.gguf --voice voice.npy --g2p-dict sea_g2p.bin --text "Xin chào các bạn." --out out.wav
target/release/dtts --model student-q8_0.gguf --voice voice.npy --phonemes-file lines.txt --out-dir out --threads 4 --batch 8
```
- Model: `donglaotts download DongLao/DongLao-TTS-v1 --formats q8_0-gguf` (hoặc `f16-gguf`, `f32-gguf`).
- `voice.npy`: xem [cpp/README.md](../cpp/README.md); hoặc tạo từ file ghi âm bằng gói Python bên dưới (`clone_voice`, `save_voice`).
- `sea_g2p.bin` (63 MB) nằm trong wheel Python `sea-g2p==0.10.0`; có thể đặt đường dẫn qua `DTTS_G2P_DICT`.
- Văn bản dài được tách câu và chèn khoảng lặng như `donglaotts.text.split_chunks`. Lệnh `dtts` chưa hỗ trợ từ điển phát âm (`lexicon.json`).

Dùng như thư viện Rust: xem ví dụ trong [src/lib.rs](src/lib.rs). `Engine::stream` trả audio từng đoạn qua callback.
Dùng từ Python: gói `donglaotts-rs`, xem [python/README.md](python/README.md); gói này hỗ trợ cả `lexicon.json`, các giọng có sẵn và clone giọng từ file ghi âm.

## Số đo
Xeon Silver 4116 (2017, 2,1 GHz, máy ảo dùng chung), 11 câu tiếng Việt, 61,5 giây audio; hai runtime ghim vào cùng các nhân CPU.
Cột "×" là số giây audio tạo ra mỗi giây. Đây là một máy cũ và có tải khác: hãy đo lại trên máy của bạn.

| q8_0 | Rust | audio đầu tiên | C++ | audio đầu tiên | Rust `--batch 11` |
|---|---|---|---|---|---|
| 1 nhân (4 câu đầu) | 4,4× | 148 ms | 2,2× | 250 ms | - |
| 4 nhân | 11,3× | 92 ms | 4,8× | 172 ms | 17,1× |
| 8 nhân | 14,9× | 71 ms | 8,2× | 101 ms | 24,8× |

`--threads` là tổng số luồng (một nửa cho mô hình, một nửa cho decoder); runtime C++ nhận số luồng cho *mỗi* phần, nên 4 nhân ứng với
`--threads 2` của nó. C++ được build với `-march=native` và tắt `target_clones`. RAM đỉnh khoảng 130 MB với q8_0.
AVX-512 chỉ bật mặc định từ Ice Lake / Zen 4: trên CPU này AVX2 nhanh hơn 10-15% (`DTTS_ISA=avx512|avx2|portable` để chọn).
Encoder giọng (`src/encoder.rs`): sai số lớn nhất so với ONNX là 2e-4 với f32 và 4e-3 với f16 (SNR 108 và 75 dB); bản ghi 5 s mất 1.1 s
với 4 luồng, ONNX mất 2.2 s. Trọng số lấy từ codec đã phát hành, gói Python tự chuyển sang GGUF.

Chưa đo: tốc độ trên ARM, macOS, Windows (ARM chưa có kernel NEON viết riêng), chất lượng nghe (MOS/WER).

## Độ đúng
```bash
cargo test --release
python3 ../cpp/tools/make_reference.py --voice voice.npy --out ref.gguf      # vector tham chiếu từ ONNX
DTTS_TEST_MODEL=student-f32.gguf DTTS_TEST_REF=ref.gguf cargo test --release
```
So với ONNX (f32, teacher-forced, các câu chạy chung một batch): sai latent tối đa 1,0e-4, EOS 4,4e-5, decoder SNR ≥ 123 dB với mọi cách chia
đoạn. q8_0: sai latent tối đa 0,64 (runtime C++: 0,68), decoder ≥ 70 dB. Cùng seed cho cùng độ dài audio như bản C++ với f32.

## Ghi nhận
Ý tưởng viết một runtime TTS tiếng Việt thuần Rust, kernel GEMV viết tay và thread pool chờ ngắn trước khi ngủ đến từ
[VieNeu-TTS-Rust](https://github.com/vuisme/VieNeu-TTS-Rust) (Apache-2.0); mã ở đây được viết riêng cho DongLao-TTS.
