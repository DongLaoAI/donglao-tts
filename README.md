<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg">
    <img src="assets/logo.svg" width="480" alt="DongLao-TTS">
  </picture>
</p>

# DongLao-TTS

Mã nguồn mở tổng hợp tiếng nói **zero-shot tiếng Việt và tiếng Anh, hỗ trợ nói lẫn hai thứ tiếng**
("Xin chào, let's start the meeting at nine"). Chỉ cần một đoạn giọng mẫu ~5 giây và văn bản.

> **Nhanh và nhẹ ngay trên CPU, không cần GPU.** Mô hình student chỉ có **28,6M tham số**. Bản ONNX và GGUF (không dùng PyTorch) cho
> **tiếng đầu tiên sau chưa đến 50 ms** khi streaming, tạo giọng nói **nhanh gấp khoảng 15–25 lần thời gian thực** trên CPU 4 luồng
> (1 phút âm thanh trong khoảng 2,5–4 giây) và chỉ dùng **87–178 MiB RAM (GGUF)** hoặc khoảng **430 MiB (ONNX)**. Bản GGUF q8_0 nặng 60 MiB.
>
> <sub>Đo trên AMD Threadripper 9960X, 4 luồng, câu dài 4–5 giây, RAM là bộ nhớ tiến trình khi đọc một câu; máy đang bận có thể chậm hơn khoảng 20%. "Tiếng đầu tiên" đo với ONNX qua `stream`
> và GGUF qua API C / `dtts_cli` (wrapper Python của GGUF hiện trả cả câu một lần). Bảng đầy đủ: [Định dạng và tốc độ](#định-dạng).</sub>

[![CI](https://github.com/DongLaoAI/donglao-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/DongLaoAI/donglao-tts/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/donglaotts?logo=pypi&logoColor=white&cacheSeconds=3600)](https://pypi.org/project/donglaotts/) [![Python](https://img.shields.io/pypi/pyversions/donglaotts?logo=python&logoColor=white&cacheSeconds=3600)](https://pypi.org/project/donglaotts/) [![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE) [![GitHub](https://img.shields.io/badge/GitHub-donglao--tts-181717?logo=github&logoColor=white)](https://github.com/DongLaoAI/donglao-tts)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DongLaoAI/donglao-tts/blob/main/examples/quickstart.ipynb) [![Hugging Face PyTorch](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-PyTorch-orange)](https://huggingface.co/DongLao/DongLao-TTS-v1) [![Hugging Face ONNX](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ONNX-blue)](https://huggingface.co/DongLao/DongLao-TTS-v1-onnx) [![Hugging Face GGUF%20f16](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-GGUF%20f16-brightgreen)](https://huggingface.co/DongLao/DongLao-TTS-v1-f16-gguf) [![Hugging Face GGUF%20q8__0](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-GGUF%20q8__0-yellowgreen)](https://huggingface.co/DongLao/DongLao-TTS-v1-q8_0-gguf)

**Tiếng Việt** | [English](README.en.md) · [Tài liệu](docs/vi/README.md) · [Weights](https://huggingface.co/DongLao/DongLao-TTS-v1)

- **Hai mô hình:** `student` (6 lớp, 28,6M tham số, nhanh, mặc định) và `teacher` (24 lớp, 85,2M, chất lượng cao nhất).
- **Dùng theo cách bạn muốn:** CLI một dòng, Python API, REST API (có endpoint kiểu OpenAI) và giao diện web.
- **Tái huấn luyện được:** đủ công thức teacher, student và pipeline dữ liệu (align → pack → phonemize).

## Cài đặt

```bash
# chạy bằng PyTorch (student + teacher); hoặc: uv pip install "donglaotts[torch]"
pip install "donglaotts[torch]"
# chỉ CPU, KHÔNG cần PyTorch (ONNX runtime, khoảng 250 MB khi cài)
pip install "donglaotts[onnx]"
pip install "donglaotts[serve]"   # giao diện web + REST API (đã gồm PyTorch)
pip install "donglaotts[all]"     # tất cả: torch, onnx, serve, export, công cụ dữ liệu
uvx --from "donglaotts[serve]" donglaotts serve    # chạy không cần cài (uv)
uv add "donglaotts[torch]"                          # thêm vào dự án uv
# bản mới nhất từ git
pip install "donglaotts[torch] @ git+https://github.com/DongLaoAI/donglao-tts"
```

Python ≥ 3.10. Gói lõi nhẹ (phoneme, CLI, wrapper C++); phần chạy mô hình là extra:

| Extra | Thêm | Dùng cho |
|---|---|---|
| `torch` | PyTorch, torchaudio, ... | `DongLaoTTS` (GPU hoặc CPU), student và teacher |
| `onnx` | onnxruntime | `OnnxTTS`, CPU, không cần PyTorch |
| `serve` | `torch` + FastAPI, uvicorn | `donglaotts serve` |
| `export` | `torch` + onnx | `donglaotts export-onnx` |
| `data` | `torch` + transformers | `donglaotts align / pack`, dữ liệu huấn luyện |
| `dev` | `all` + pytest, ruff | đóng góp mã nguồn |

Nên có GPU khi chạy PyTorch; student vẫn chạy được trên CPU. Triển khai chỉ CPU thì dùng bản ONNX hoặc GGUF (xem [Định dạng](#định-dạng)).

## Bắt đầu nhanh

Weight được **tự tải từ Hugging Face** ở lần chạy đầu và lưu cache. Mỗi định dạng là một repo riêng, bạn chỉ tải định dạng mình dùng:

| Định dạng | Cài | Repo tải về | Dùng khi |
|---|---|---|---|
| PyTorch | `pip install "donglaotts[torch]"` | `DongLao/DongLao-TTS-v1` | có GPU, cần chất lượng cao nhất (student và teacher) |
| ONNX | `pip install "donglaotts[onnx]"` | `DongLao/DongLao-TTS-v1-onnx` | chỉ có CPU, không muốn cài PyTorch |
| GGUF | `pip install "donglaotts[onnx]"` + build C++ | `DongLao/DongLao-TTS-v1-f16-gguf` (hoặc `q8_0`, `f32`) | nhẹ nhất, chạy runtime C++ |

### Dòng lệnh

```bash
donglaotts say "Xin chào các bạn, hôm nay trời đẹp quá. Let's test the meeting at nine." \
    --voice preset:hoang-nam --weights DongLao/DongLao-TTS-v1 --out hello.wav
# ONNX, không dùng PyTorch
donglaotts say "Xin chào các bạn." --voice preset:hoang-nam \
    --weights DongLao/DongLao-TTS-v1-onnx --out hello.wav
```

`--voice` là giọng có sẵn (`preset:<id>`, xem [Giọng có sẵn](#giọng-có-sẵn-không-cần-ghi-âm)) hoặc file âm thanh sạch dài 3–10 giây của bạn
(dùng tối đa 5 giây, cắt ở chỗ ngắt nghỉ). Thêm `--variant teacher` để có chất lượng tốt nhất (PyTorch, xem bên dưới cách tải teacher).

Muốn tải trước để chạy offline:

```bash
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch,onnx          # chỉ student
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch --variants student,teacher   # thêm teacher
donglaotts say "Xin chào." --voice preset:hoang-nam --weights weights/v1 --out a.wav                    # PyTorch
donglaotts say "Xin chào." --voice preset:hoang-nam --weights weights/v1 --backend onnx --out a.wav     # ONNX
```

Mặc định chỉ tải student; muốn chạy `--variant teacher` thì phải tải teacher như trên. Bản ONNX chỉ có student. GGUF dùng qua Python (xem bên dưới).

### Python

**PyTorch** (GPU hoặc CPU):

```python
from donglaotts import DongLaoTTS

# tự tải; variant="teacher" cho chất lượng cao nhất
tts = DongLaoTTS.from_pretrained("DongLao/DongLao-TTS-v1")
voice = DongLaoTTS.load_voice("preset:hoang-nam")            # giọng có sẵn
# hoặc giọng của bạn (lưu lại: tts.save_voice("me.npy", voice)):
# voice = tts.encode_voice("giong_cua_toi.wav")
out = tts.synthesize("Xin chào, đây là DongLao-TTS.", voice, seed=0)
# out.audio (numpy), out.sample_rate (24000)
out.save("hello.wav")
```

**ONNX** (CPU, không cần PyTorch):

```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("DongLao/DongLao-TTS-v1-onnx")  # tự tải (464 MiB)
# hoặc giọng của bạn: tts.encode_voice("giong_cua_toi.wav")
voice = OnnxTTS.load_voice("preset:hoang-nam")
# numpy float32, 24 kHz, câu dài tự tách
wav = tts.synthesize_long("Xin chào, đây là DongLao-TTS.", voice, seed=0)
tts.save("hello.wav", wav)
```

**GGUF** (runtime C++, nhẹ nhất; build C++ một lần, cần cmake và trình biên dịch C++17):

```bash
git clone https://github.com/DongLaoAI/donglao-tts
cd donglao-tts/cpp && tools/build.sh native && cd ../..
pip install "donglaotts[onnx]" huggingface_hub soundfile
```
```python
import sys

import soundfile as sf
from huggingface_hub import snapshot_download

sys.path.insert(0, "donglao-tts/cpp/tools")
from dtts_py import CppTTS
from donglaotts.voices import load_preset

# tự tải (77 MiB); q8_0: 60 MiB
model = snapshot_download("DongLao/DongLao-TTS-v1-f16-gguf")
tts = CppTTS(
    f"{model}/student-f16.gguf",
    lib="donglao-tts/cpp/build-native/libdtts_c.so",
    vocab=f"{model}/phonemes.json",
)
wav, info = tts.synthesize("Xin chào, đây là DongLao-TTS.", load_preset("hoang-nam"), seed=0)
sf.write("hello.wav", wav, tts.sample_rate)
```

Giọng của bạn với GGUF: `VoiceEncoder.from_pretrained("DongLao/DongLao-TTS-v1-onnx").encode("giong_cua_toi.wav")` chỉ tải 3 file encoder nhỏ (không cần PyTorch).
Chi tiết từng định dạng: [Định dạng](#định-dạng) và [docs/vi/FORMATS.md](docs/vi/FORMATS.md).

### Giọng có sẵn (không cần ghi âm)

Có sẵn các giọng tổng hợp đã đặt tên (nữ và nam, nhiều độ tuổi); chọn bằng `preset:<id>`:

```bash
# liệt kê: id, tên, giới tính, độ tuổi, giọng, vùng miền
donglaotts voices
donglaotts say "Xin chào các bạn." --voice preset:hoang-nam --out hello.wav
```
```python
# OnnxTTS.load_voice(...) cũng được; donglaotts.voices.presets() liệt kê
voice = DongLaoTTS.load_voice("preset:hoang-nam")
tts.synthesize("Xin chào các bạn.", voice, seed=0).save("hello.wav")
```

Trên giao diện web, khung **Chọn giọng nói** liệt kê mọi giọng (tìm theo tên, lọc giới tính / vùng miền / độ tuổi, yêu thích, gần dùng, ▶ phát đoạn gốc). Nhãn vùng miền (`Bắc` / `Nam`) mặc định để trống
vì bộ giọng nguồn không có nhãn vùng: hãy nghe rồi gán trong **Quản lý giọng** (lưu trong thư mục voices của bạn). *Clone giọng (Tải lên)* và *Clone giọng (Ghi âm)* nhân bản giọng bất kỳ từ một đoạn ghi âm.

### Python: batch, streaming, batch + streaming

```python
# một câu, streaming: nhận từng đoạn âm thanh ngay khi sinh xong (PyTorch và ONNX)
for piece in tts.stream("Nghe ngay khi vừa có âm thanh.", voice, seed=0):
    play(piece)                                          # float32 numpy, 24 kHz

# nhiều câu một lúc (chế độ thông lượng, hiệu quả nhất trên GPU)
# list Synthesis
outs = tts.synthesize_batch(["Câu thứ nhất.", "Câu thứ hai."], voice, seed=0)

# nhiều câu một lúc VÀ streaming: mỗi câu được trả ngay khi có âm thanh
pieces = {}
texts = ["Vâng.", "Hôm nay trời đẹp, chúng ta cùng đi dạo nhé."]
for i, piece, last in tts.stream_batch(texts, voice, seed=0):
    # i = câu nào; last=True: kết thúc câu đó
    pieces.setdefault(i, []).append(piece)
```

Câu ngắn xong sớm và được trả ngay, không phải chờ câu dài nhất trong batch. `OnnxTTS` có đủ ba lệnh gọi này
(`stream`, `synthesize_batch`, `stream_batch`; xem [model card ONNX](https://huggingface.co/DongLao/DongLao-TTS-v1-onnx) và [docs/vi/FORMATS.md](docs/vi/FORMATS.md)).
Độ trễ và thông lượng đã đo: [docs/bench/bench_stream_batch.json](docs/bench/bench_stream_batch.json).

### Sửa từ đọc sai (tự chỉnh phoneme)

Văn bản được chuyển thành phoneme bằng [sea-g2p](https://github.com/pnnbao97/sea-g2p). Không có gì bị khóa cứng: xem cách đọc, sửa lại, rồi đưa phoneme đã sửa vào mô hình.
Hay gặp nhất là từ viết tắt và tên riêng nước ngoài. Ví dụ dưới đây sửa hai từ trong một câu.

**Bước 1. Xem mô hình sẽ đọc thế nào**

```python
from donglaotts import Phonemes, phonemize

text = "Mã OTP của bạn là 123456, vui lòng tải ứng dụng Zalo."
ph = phonemize(text)
print(ph)
# mˈaː5 ˈo t̪ˈe fˈe kˌuə4 bˈaː6n lˌaː2 mˈo6t̪ tʃˈam ... vˈuj lˈɔ2ŋ t̪ˈaː4j ˈyɜŋ zˈu6ŋ zˈɑːloʊ.
```

Mỗi từ là một cụm ký hiệu cách nhau bằng dấu cách. Hai chỗ chưa như ý:
- `OTP` thành `ˈo t̪ˈe fˈe` ("ô tê phê": đọc từng chữ cái theo tiếng Việt), trong khi ta muốn "ô-ti-pi".
- `Zalo` thành `zˈɑːloʊ` (kiểu tiếng Anh), trong khi ta muốn "da-lô".

**Bước 2. Lấy cách đọc đúng, không cần thuộc ký hiệu**: cho sea-g2p đọc một cách viết khác của chính từ đó.

```python
# ˈoʊ tˈiː pˈiː   (đánh vần chữ cái kiểu tiếng Anh)
print(phonemize("oh tee pee", "en"))
# zˈaː lˈo         (viết theo cách đọc tiếng Việt)
print(phonemize("da lô", "vi"))
```

**Bước 3. Thay vào đúng đoạn cần sửa rồi đọc**

```python
fixed = str(ph).replace("ˈo t̪ˈe fˈe", "ˈoʊ tˈiː pˈiː").replace("zˈɑːloʊ", "zˈaː lˈo")

from donglaotts import DongLaoTTS
tts = DongLaoTTS.from_pretrained("DongLao/DongLao-TTS-v1")
voice = DongLaoTTS.load_voice("preset:hoang-nam")
tts.synthesize(Phonemes(fixed), voice, seed=0).save("fixed.wav")
```

Cách tiện hơn khi sửa nhiều chỗ: ghép từng phần, chỗ nào cần sửa thì tự viết phoneme.

```python
parts = [
    phonemize("Mã"),
    "ˈoʊ tˈiː pˈiː",                                       # OTP, viết tay
    phonemize("của bạn là 123456, vui lòng tải ứng dụng"),
    "zˈaː lˈo.",                                           # Zalo, viết tay
]
tts.synthesize(Phonemes(" ".join(str(p) for p in parts)), voice, seed=0).save("fixed.wav")
```

**Cách đọc ký hiệu**
- `ˈ` nhấn chính, `ˌ` nhấn phụ, `ː` âm dài; dấu cách ngăn các âm tiết/từ, dấu câu (`,` `.`) tạo chỗ ngắt nghỉ.
- Thanh điệu tiếng Việt (ví dụ với "ma"): ngang `mˈaː`, huyền `mˌaː2`, hỏi `mˈaː4`, ngã `mˈaː5`, nặng `mˈaː6`, sắc `mˈaːɜ`. Muốn đổi "mã" thành "má" thì thay `mˈaː5` bằng `mˈaːɜ`.
- Chỉ dùng các ký hiệu có trong kết quả của `phonemize` (bộ 73 ký hiệu). Ký hiệu lạ bị bỏ qua và có cảnh báo trong log.
- Sửa càng ít càng tốt: chỉ thay đoạn sai, giữ nguyên phần còn lại.

`Phonemes(...)` được đọc nguyên văn (không chuẩn hóa, không tách câu, không tự thêm dấu chấm); một giá trị là một phát ngôn dài tối đa khoảng 20 s.
Dùng được với `synthesize`, `stream`, `synthesize_batch`, `stream_batch`, `OnnxTTS` và `CppTTS.synthesize_phonemes`.
Dòng lệnh: `donglaotts say "Xin chào" --voice preset:hoang-nam --show-phonemes` in cách đọc, `donglaotts say "<phoneme>" --voice preset:hoang-nam --phonemes` đọc chuỗi đã sửa.
Qua REST: `POST /api/phonemize` (trường `text`) trả `{"phonemes": "..."}`, sau đó `POST /api/tts` với `phonemes=true` và chuỗi đã sửa làm `text`.

### Giao diện web và API

Chạy giao diện web trên máy của bạn (mọi thứ chạy cục bộ, không cần tài khoản):

```bash
pip install "donglaotts[serve]"          # 1. cài (giao diện web + REST API)
donglaotts serve                         # 2. chạy, rồi mở http://127.0.0.1:8000
```

Không truyền tùy chọn thì server dùng thư mục `weights/v1` nếu có, nếu không sẽ **tự tải weight từ Hugging Face**
(`DongLao/DongLao-TTS-v1`, lưu cache ở `~/.cache/donglaotts`, đổi bằng biến `DONGLAOTTS_HOME`). Mỗi model trong ô **Mô hình**
là một repo riêng và chỉ được tải khi bạn dùng lần đầu, nên không bao giờ tải định dạng mà bạn không chạy:

| Model trong giao diện | Tải về | Cần thêm |
|---|---|---|
| student / teacher (PyTorch) | repo PyTorch (chỉ biến thể đã chọn + codec) | `donglaotts[serve]` (đã gồm PyTorch) |
| student (ONNX) | `DongLao-TTS-v1-onnx`, 464 MiB | không cần gì thêm, không dùng PyTorch khi chạy |
| student (GGUF f16 / q8_0 / f32) | `DongLao-TTS-v1-<độ chính xác>-gguf`, 60-152 MiB | runtime C++ đã build một lần (`cd cpp && tools/build.sh native`, xem [cpp/README.md](cpp/README.md)) |

Clone giọng từ file ghi âm của bạn bằng model GGUF sẽ tải thêm 3 file encoder nhỏ của repo ONNX (khoảng 312 MiB); giọng có sẵn thì không cần gì.

```bash
# chỉ model ONNX (model đầu tiên được nạp khi khởi động)
donglaotts serve --variants onnx
# thư mục cục bộ tạo bởi `donglaotts download`
donglaotts serve --weights weights/v1
donglaotts serve --port 9000 --device cpu                 # đổi cổng / ép chạy CPU
donglaotts serve --api-key $KEY --host 0.0.0.0            # mở cho cả mạng: luôn đặt key
```

Lần chạy đầu tải model đầu tiên nên trang mở chậm hơn một chút (tiến trình hiện ở terminal). Dừng server bằng Ctrl+C.
Giao diện web (Việt/Anh, sáng/tối) cho phép chọn giọng có sẵn hoặc clone giọng (tải lên, ghi âm), chọn ngôn ngữ, mô hình, tốc độ, cao độ, âm lượng, tạo và nghe kèm dạng sóng, tải về; ngoài ra có lịch sử, quản lý giọng đã lưu và thông tin thiết bị, bộ nhớ đang dùng.
Chi tiết API: [docs/API.md](docs/API.md) (tài liệu tương tác ở `/docs`).

## Định dạng

Mỗi định dạng và độ chính xác là **một repo Hugging Face riêng**, bạn chỉ tải thứ cần dùng:

| Repo | Nội dung | Dùng cho |
|---|---|---|
| `DongLao/DongLao-TTS-v1` | PyTorch student + teacher (safetensors fp32/bf16), checkpoint huấn luyện, codec, phonemes | GPU/CPU, server, batch, tiếp tục, chưng cất |
| `DongLao/DongLao-TTS-v1-onnx` | student ONNX (+ encoder, decoder streaming) | CPU với ONNX Runtime, không cần PyTorch |
| `DongLao/DongLao-TTS-v1-f32-gguf` / `-f16-gguf` / `-q8_0-gguf` | student GGUF, 152 / 77 / 60 MiB | runtime C++ trong [cpp/](cpp/), RTF 0,036-0,043 trên 4 luồng CPU, RAM 87-178 MiB |

```bash
# -> weights/v1/{pytorch,onnx/student,gguf/student}
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch,onnx,f16-gguf
# ONNX
python -m donglaotts.onnx --model weights/v1/onnx/student --ref giong_cua_toi.wav --text "Xin chào"
# GGUF
cd cpp && tools/build.sh native && build-native/dtts_cli --model ../weights/v1/gguf/student/student-f16.gguf --voice voice.npy --phonemes-file lines.txt
```
Tự xuất từ checkpoint của bạn: `scripts/export_formats.sh weights/v1`; tạo thư mục upload cho từng repo: `python scripts/prepare_hf.py --owner TEN_CUA_BAN`.
File âm thanh mẫu (giọng tham chiếu từ tập huấn luyện -> giọng clone, tiếng Việt / tiếng Anh / trộn), tốc độ theo sample và theo batch kèm RAM và VRAM, và mất mát chất lượng f16/q8_0 có trong model card của từng repo. Chi tiết: [docs/vi/FORMATS.md](docs/vi/FORMATS.md).

## Huấn luyện

```bash
donglaotts align    data/my.jsonl data/my_aligned.jsonl --model <mô-hình-ctc-cho-ngôn-ngữ-của-bạn>
donglaotts pack     data/my_aligned.jsonl --out data/my
donglaotts phonemize --train data/my/train_packed.jsonl --out-train data/my/phones_train \
                     --valid data/my/valid_aligned.jsonl --out-valid data/my/phones_valid
# teacher: 400k bước, tự tiếp tục nếu bị ngắt
donglaotts train configs/train/teacher.yaml
# student: chưng cất theo độ sâu, đã gộp CFG
donglaotts train configs/train/student.yaml
donglaotts export --teacher runs/teacher/checkpoint_00400000.pt \
                  --student runs/student/checkpoint_00200000.pt --out weights/mine
```

Chi tiết: [docs/DATA.md](docs/DATA.md) (chuẩn bị dữ liệu), [docs/TRAINING.md](docs/TRAINING.md) (teacher → student),
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (kiến trúc). Script tiện ích trong [scripts/](scripts/), ví dụ trong [examples/](examples/).

## Giới hạn

- Giọng mẫu càng sạch càng tốt; mô hình không bền với nhiễu trong giọng mẫu.
- Văn bản được đọc đúng như viết: hãy viết chữ cho số, ngày tháng, từ viết tắt (chưa có bộ chuẩn hoá văn bản).
- Mỗi câu tối đa 20 giây; văn bản dài được tự động tách câu.
- Nhân bản giọng có thể bị lạm dụng: chỉ dùng giọng bạn có quyền sử dụng và nên ghi rõ đây là âm thanh tổng hợp.

## Nguồn tham khảo và ghi công

DongLao-TTS xây dựng trên các dự án sau, hãy ghi công khi sử dụng:

- **Pocket TTS** (Kyutai, MIT): kiến trúc transformer nhân quả + flow head trên latent liên tục, các module streaming và công thức teacher/student (chưng cất theo độ sâu, bake CFG). https://github.com/kyutai-labs/pocket-tts
- **CuteTTS** (OPPO, Apache-2.0): audio VAE 64 chiều, encoder của nó là encoder đóng băng của codec. https://huggingface.co/OPPOer/CuteTTS (các lớp VAE dẫn xuất từ Descript Audio Codec, MIT).
- **Lagrangian Self Distillation** (arXiv 2505.18825), **Polar Express** (arXiv 2505.16932, dùng trong optimizer Muon), **SimpleMLPAdaLN** (arXiv 2406.11838), **RoPE** (arXiv 2104.09864).
- **sea-g2p** (Apache-2.0): front end phiên âm Việt + Anh. **ggml** (MIT): runtime C++ trên CPU.
- Dữ liệu huấn luyện: DongLaoAudio-Vi-5000h, DongLaoAudio-Vi-En-2000h, HiFiTTS-2.

Chi tiết giấy phép: [NOTICE](NOTICE).

## Trích dẫn

```bibtex
@misc{donglaotts2026,
  title        = {DongLao-TTS: Zero-shot Vietnamese and English Text-to-Speech with Code-switching},
  author       = {Y Hop Nguyen and Van Toi Giap and Nhat Nam Mai},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/DongLao/DongLao-TTS-v1}},
  note         = {Code: https://github.com/DongLaoAI/donglao-tts}
}
```
(cũng có trong [CITATION.cff](CITATION.cff))

## Giấy phép

Mã nguồn: MIT ([LICENSE](LICENSE), ghi công bên thứ ba trong [NOTICE](NOTICE)). Weights cũng theo giấy phép MIT (xem model card).
