**Tiếng Việt** | [English](README.en.md)

# Runtime C++ của DongLao-TTS (ggml / GGUF)

Suy luận **student** trên CPU không cần Python hay ONNX Runtime: backbone 6 lớp + flow head một bước + decoder streaming.
Phụ thuộc runtime duy nhất ngoài ggml (đi kèm trong `third_party/ggml`) là phần xử lý văn bản (sea-g2p), nạp bằng `dlopen`
khi bạn đưa văn bản thay vì phoneme.

## Build
```bash
cd cpp && tools/build.sh native        # hoặc: x86-avx2 | x86-baseline | arm64 | arm64-dotprod   -> build-<tên>/
```
ggml chỉ CPU, bật llamafile (tinyBLAS), tắt OpenMP, dùng thread pool riêng. ARM mới được kiểm tra độ đúng dưới qemu; tốc độ ARM chưa đo.

## Model (`weights/v1/gguf/student/`; trên Hugging Face mỗi độ chính xác một repo: `DongLao/DongLao-TTS-v1-f32-gguf`, `-f16-gguf`, `-q8_0-gguf`; `donglaotts download DongLao/DongLao-TTS-v1 --formats f16-gguf`)
| file | dung lượng | độ chính xác LM / head / decoder |
|---|---|---|
| `student-f32.gguf` | 152 MiB | f32 |
| `student-f16.gguf` | 77 MiB | f16 |
| `student-q8_0.gguf` | 60 MiB | LM q8_0, flow head f16, decoder f16 |

Tự tạo: `python3 tools/convert_gguf.py --models ../weights/v1/onnx/student --out m.gguf --lm-type f16 --dec-type f16`
(cần `pip install onnx gguf numpy`; `--override REGEX=TYPE` để chỉnh từng tensor).
GGUF được chuyển từ bản ONNX đã kiểm chứng (`donglaotts export-onnx`), nên checkpoint, EMA và các hằng số đã gộp là như nhau.

## Chạy
```bash
python3 tools/phonemize.py texts.txt > lines.txt                      # mỗi dòng một văn bản -> "phoneme<TAB>seed" (cần donglaotts + sea-g2p)
build-native/dtts_cli --model ../weights/v1/gguf/student/student-f16.gguf --voice voice.npy \
                      --phonemes-file lines.txt --out-dir out --threads 4
```
`voice.npy` = prompt giọng `[frames, 64]` float32. Tạo một lần cho mỗi giọng (encoder **chưa** được port sang C++):
```python
from donglaotts import DongLaoTTS
tts = DongLaoTTS.from_pretrained("weights/v1"); DongLaoTTS.save_voice("voice.npy", tts.encode_voice("ref.wav"))
# hoặc không cần PyTorch khi chạy: OnnxTTS("weights/v1/onnx/student").encode_voice("ref.wav") + save_voice
```
Với thư viện C sea-g2p: `dtts_cli ... --text "Xin chào" --g2p-lib libsea_g2p_rs.so --g2p-dict sea_g2p.bin`
(xem `third_party/sea_g2p/README.md`; từ điển nặng 63 MB, lớn hơn cả weights TTS).
C API ổn định: `src/dtts_c.h` (wrapper Python `tools/dtts_py.py`).

## Số đo (`scripts/bench.py`, server x86 48 nhân dùng chung, 4 luồng, câu trung bình 4,4 giây; sai số khoảng ±15%)
| model | độ trễ | RTF | audio đầu tiên | LM ms/khung | decoder ms/khung | RSS |
|---|---|---|---|---|---|---|
| f32 | 194 ms | 0,043 | 28 ms | 2,5 | - | 178 MiB |
| f16 | 189 ms | 0,043 | 26 ms | 0,89 | 1,33 | 104 MiB |
| q8_0 | 161 ms | 0,036 | 19 ms | 0,56 | 1,35 | 87 MiB |

Thông lượng khi chạy nhiều tiến trình (tổng 4 luồng CPU): q8_0 đạt 24,8 / 40,6 / 51,3 giây audio mỗi giây với 1 / 2 / 4 tiến trình.
Mất mát chất lượng của f16 và q8_0: xem model card (mỗi repo GGUF); `tools/eval_quality.py` tái lập số liệu này.

Độ đúng so với ONNX tham chiếu (f32, teacher-forced, `tools/make_reference.py` + `ctest`): sai latent tối đa 4,3e-5, EOS 7,2e-5,
decoder SNR 120 dB, khung EOS trùng khớp 3/3 trường hợp. q8_0 lượng tử hóa cả activation (sai số mỗi bước 1–5%); latent sinh tự do sẽ lệch dần,
vì vậy hãy đánh giá chất lượng bằng WER/MOS, không phải sai số latent.

## Test
`build-native/test_fastmath`; kiểm tra độ đúng (cần `m.gguf` và `ref.gguf` từ `tools/make_reference.py --voice voice.npy --out ref.gguf`):
`build-native/test_lm m.gguf ref.gguf 4 f32 1 1e-4`, `build-native/test_dec m.gguf ref.gguf 4 4 1 1e-5`.

ggml được đưa vào `third_party/ggml` của git repository (không có trong sdist PyPI). Upstream: ggml-org/ggml, commit d314a447.
