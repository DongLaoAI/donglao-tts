<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg">
    <img src="assets/logo.svg" width="480" alt="DongLao-TTS">
  </picture>
</p>

# DongLao-TTS: Chuyển văn bản thành giọng nói tiếng Việt - Anh, nhân bản giọng zero-shot

**DongLao-TTS** là mô hình text-to-speech (TTS) mã nguồn mở, gọn nhẹ, chạy ngay trên thiết bị cho **tiếng Việt và tiếng Anh**,
có **nhân bản giọng zero-shot** và **nói lẫn Việt - Anh trong cùng một câu** ("Xin chào, let's start the meeting at nine").
Chỉ cần một đoạn giọng mẫu khoảng 5 giây và văn bản là có giọng nói đúng giọng đó, không cần huấn luyện lại.

Mô hình hướng tới **suy luận trên CPU với độ trễ thấp**: streaming thời gian thực và tổng hợp giọng nói offline, không cần GPU, không cần PyTorch.
Mô hình student 28,6M tham số chạy được bằng PyTorch, ONNX Runtime hoặc GGUF qua một runtime C++ nhỏ.

> **Benchmark** (AMD Threadripper 9960X, 4 luồng CPU, mỗi lần một câu): bản GGUF q8_0 đạt
> **thời gian đến tiếng đầu tiên (TTFA) 19 ms**, hệ số thời gian thực (RTF) **0,036** (nhanh gấp 27,6 lần thời gian thực) và chỉ dùng **87 MiB RAM**;
> file model nặng 60 MiB. Bản ONNX: TTFA 34 ms, nhanh gấp 18,2 lần thời gian thực, 434 MiB RAM.
> Điều kiện đo, định nghĩa và lệnh để chạy lại: [Benchmark hiệu năng](#benchmark-hiệu-năng).

[![CI](https://github.com/DongLaoAI/donglao-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/DongLaoAI/donglao-tts/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/donglaotts?logo=pypi&logoColor=white&cacheSeconds=3600)](https://pypi.org/project/donglaotts/) [![Python](https://img.shields.io/pypi/pyversions/donglaotts?logo=python&logoColor=white&cacheSeconds=3600)](https://pypi.org/project/donglaotts/) [![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE) [![GitHub](https://img.shields.io/badge/GitHub-donglao--tts-181717?logo=github&logoColor=white)](https://github.com/DongLaoAI/donglao-tts)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DongLaoAI/donglao-tts/blob/main/examples/quickstart.ipynb) [![Hugging Face PyTorch](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-PyTorch-orange)](https://huggingface.co/DongLao/DongLao-TTS-v1) [![Hugging Face ONNX](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ONNX-blue)](https://huggingface.co/DongLao/DongLao-TTS-v1-onnx) [![Hugging Face GGUF%20f16](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-GGUF%20f16-brightgreen)](https://huggingface.co/DongLao/DongLao-TTS-v1-f16-gguf) [![Hugging Face GGUF%20q8__0](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-GGUF%20q8__0-yellowgreen)](https://huggingface.co/DongLao/DongLao-TTS-v1-q8_0-gguf) [![Hugging Face v2](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-v2-orange)](https://huggingface.co/DongLao/DongLao-TTS-v2)

[English](README.md) | **Tiếng Việt** · [Tài liệu](docs/vi/README.md) · [Weights v1](https://huggingface.co/DongLao/DongLao-TTS-v1) · [Weights v2](https://huggingface.co/DongLao/DongLao-TTS-v2)

- **Nhân bản giọng zero-shot** từ khoảng 5 giây âm thanh mẫu, hoặc dùng một trong 655 giọng có sẵn.
- **Tiếng Việt, tiếng Anh và nói lẫn hai thứ tiếng** trong cùng một câu.
- **Ưu tiên CPU, chạy offline:** bản ONNX và GGUF không cần PyTorch, không cần GPU; tải weights xong thì không có gì rời khỏi máy bạn.
- **Streaming thời gian thực** (tiếng đầu tiên sau một frame 80 ms) và tổng hợp theo lô.
- **Ba runtime:** PyTorch (GPU hoặc CPU), ONNX Runtime và GGUF (f32 / f16 / q8_0) qua runtime C++.
- **Hai mô hình:** `student` (6 lớp, 28,6M tham số, nhanh, mặc định) và `teacher` (24 lớp, 85,2M tham số, chất lượng cao nhất).
- **Dùng theo cách bạn muốn:** CLI một dòng, Python API, REST API (có endpoint `/v1/audio/speech` tương thích OpenAI) và giao diện web.
- **Tái huấn luyện được:** đủ công thức teacher, student và pipeline dữ liệu (align → pack → phonemize).

> v2 (v1 thêm speaker embedding) đã có trong mã nguồn; trọng số chưa phát hành: [docs/vi/V2.md](docs/vi/V2.md).
>
> Repo Hugging Face của v2 (mở được khi trọng số phát hành): [PyTorch](https://huggingface.co/DongLao/DongLao-TTS-v2) · [ONNX](https://huggingface.co/DongLao/DongLao-TTS-v2-onnx) · [GGUF f32](https://huggingface.co/DongLao/DongLao-TTS-v2-f32-gguf) · [f16](https://huggingface.co/DongLao/DongLao-TTS-v2-f16-gguf) · [q8_0](https://huggingface.co/DongLao/DongLao-TTS-v2-q8_0-gguf).

## Mục lục

- [Thông số mô hình](#thông-số-mô-hình)
- [Benchmark hiệu năng](#benchmark-hiệu-năng)
  - [Cách đo](#cách-đo)
  - [Đọc một câu](#đọc-một-câu)
  - [Đọc nhiều câu cùng lúc](#đọc-nhiều-câu-cùng-lúc)
- [Nghe thử](#nghe-thử)
- [Cài đặt](#cài-đặt)
- [Bắt đầu nhanh](#bắt-đầu-nhanh)
  - [Dòng lệnh](#dòng-lệnh)
  - [Python](#python)
    - [A. PyTorch (GPU hoặc CPU)](#a-pytorch-gpu-hoặc-cpu)
    - [B. ONNX (chỉ CPU, không cần PyTorch)](#b-onnx-chỉ-cpu-không-cần-pytorch)
    - [C. GGUF (runtime C++, nhẹ nhất)](#c-gguf-runtime-c-nhẹ-nhất)
  - [Giọng có sẵn (không cần ghi âm)](#giọng-có-sẵn-không-cần-ghi-âm)
  - [Python: streaming, batch, batch + streaming](#python-streaming-batch-batch--streaming)
  - [Sửa phát âm (từ điển JSON, áp dụng mọi lần chạy)](#sửa-phát-âm-từ-điển-json-áp-dụng-mọi-lần-chạy)
  - [Giao diện web và API](#giao-diện-web-và-api)
  - [Đổi cổng và địa chỉ truy cập](#đổi-cổng-và-địa-chỉ-truy-cập)
- [Định dạng](#định-dạng)
- [Trường hợp sử dụng](#trường-hợp-sử-dụng)
- [Dữ liệu huấn luyện](#dữ-liệu-huấn-luyện)
- [Kiến trúc](#kiến-trúc)
- [Huấn luyện](#huấn-luyện)
- [Câu hỏi thường gặp](#câu-hỏi-thường-gặp)
- [Tài liệu](#tài-liệu)
- [Giới hạn và sử dụng có trách nhiệm](#giới-hạn-và-sử-dụng-có-trách-nhiệm)
- [Nguồn tham khảo và ghi công](#nguồn-tham-khảo-và-ghi-công)
- [Trích dẫn](#trích-dẫn)
- [Giấy phép](#giấy-phép)

<p align="center"><img src="assets/screenshots/ui-dark-tts-vi.png" alt="Giao diện web DongLao Studio (chế độ tối): tạo giọng nói" width="900"></p>

<p align="center"><em>Giao diện sử dụng của DongLao-TTS</em></p>

## Thông số mô hình

| Thông số | DongLao-TTS |
|---|---|
| Tác vụ | Text-to-speech, nhân bản giọng zero-shot |
| Ngôn ngữ | Tiếng Việt, tiếng Anh (nói lẫn Việt - Anh trong cùng một câu) |
| Mô hình student | 6 lớp, 28,6M tham số (phần language model); khoảng 40M tham số tính cả decoder codec 11,5M mà file ONNX và GGUF cũng chứa |
| Mô hình teacher | 24 lớp, 85,2M tham số (chất lượng cao nhất; chỉ PyTorch) |
| Biểu diễn | latent liên tục 64 chiều ở 12,5 Hz, causal transformer + flow-matching head, đầu vào là phoneme ([sea-g2p](https://github.com/pnnbao97/sea-g2p)) |
| Encoder giọng | encoder codec đóng băng (82M tham số), chỉ dùng để clone giọng từ file ghi âm; giọng có sẵn không cần |
| Âm thanh mẫu | khoảng 5 giây (bản ghi sạch 3-10 giây; dùng tối đa 5 giây, cắt ở chỗ nghỉ) |
| Âm thanh đầu ra | 24 kHz mono |
| Suy luận | CPU hoặc GPU (PyTorch); CPU (ONNX Runtime, GGUF) |
| Backend | PyTorch, ONNX, GGUF (runtime C++, ggml) |
| Lượng tử hóa | GGUF f32 (152 MiB), f16 (77 MiB), q8_0 (60 MiB) |
| Streaming | có (PyTorch, ONNX, GGUF) |
| Suy luận theo lô | có (PyTorch, ONNX) |
| Dùng offline | có, sau khi tải weights (`donglaotts download`) |
| Giao diện | Python API, CLI, REST API (+ endpoint tương thích OpenAI), giao diện web |
| Gói Python | [`donglaotts`](https://pypi.org/project/donglaotts/) (không có dấu gạch ngang), Python ≥ 3.10 |
| Dữ liệu huấn luyện | DongLaoAudio-Vi-5000h, DongLaoAudio-Vi-En-2000h, HiFiTTS-2 ([chi tiết](#dữ-liệu-huấn-luyện)) |
| Giấy phép | MIT (mã nguồn và weights) |

<a id="tốc-độ"></a>
## Benchmark hiệu năng

Đo trên CPU AMD Threadripper 9960X (4 luồng) và GPU NVIDIA RTX 5090 bằng `scripts/bench.py`
(kết quả thô trong [docs/bench/](docs/bench/)). Đây là số đo của chính dự án; hãy chạy script trên phần cứng của bạn để so sánh.

### Cách đo

- **Thống kê:** **trung vị** trên các câu thử (mặc định 20 câu, `--n`; mỗi câu khoảng 5 giây tiếng nói), sau một lần tổng hợp khởi động, nên đây là số đo
  **khi đã nạp sẵn** (thời gian nạp model không tính). Các dòng theo lô: trung vị của 3 lần lặp (`--reps`). Nên chạy trên máy rảnh: số đo lệch khoảng ±15 % khi CPU hoặc GPU đang dùng chung.
- **Định nghĩa:** *RTF* = thời gian xử lý / độ dài âm thanh (càng thấp càng nhanh); *Nhanh gấp* = 1 / RTF; *TTFA* = thời gian từ lúc gọi đến khi có mẩu âm thanh đầu tiên
  (một frame codec, 80 ms âm thanh) khi streaming.
- **Phần được tính giờ:** giọng được đưa vào dưới dạng file latent đã mã hóa sẵn (`voice.npy`), nên **không tính thời gian mã hóa giọng**, và RAM cũng không gồm encoder giọng ONNX 312 MiB
  (clone giọng từ file ghi âm mới nạp nó). Số đo PyTorch và ONNX bắt đầu từ **văn bản** (có tính bước xử lý văn bản sea-g2p); số đo GGUF bắt đầu từ
  **phoneme** (bước xử lý văn bản đã chạy trước).
- **RAM / VRAM:** bộ nhớ thường trú của tiến trình chạy model và bộ nhớ GPU đỉnh.
- **Chưa ghi trong file kết quả:** hệ điều hành và phiên bản thư viện. Hãy ghi kèm khi bạn so sánh số đo.

Chạy lại:

```bash
python scripts/bench.py --weights weights/v1 --voice voice.npy --texts texts.txt \
    --pytorch cuda,cpu --onnx --gguf cpp/build-native/dtts_cli --threads 4 --out bench.json
```

`voice.npy` là giọng đã mã hóa sẵn `[frames, 64]`, `texts.txt` mỗi dòng một câu.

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

## Nghe thử

Các mẫu (giọng tham chiếu lấy từ tập huấn luyện và giọng nói được nhân bản từ đó, bằng tiếng Việt, tiếng Anh và nói lẫn Việt - Anh, kèm chất lượng của f16 / q8_0)
nghe trực tiếp trên các model card Hugging Face: [PyTorch](https://huggingface.co/DongLao/DongLao-TTS-v1) · [ONNX](https://huggingface.co/DongLao/DongLao-TTS-v1-onnx) ·
[GGUF f16](https://huggingface.co/DongLao/DongLao-TTS-v1-f16-gguf) · [GGUF q8_0](https://huggingface.co/DongLao/DongLao-TTS-v1-q8_0-gguf).
Để nghe trên máy bạn: `donglaotts say "Xin chào các bạn, let's test the meeting at nine." --voice bich-tinh --out hello.wav` (xem [Bắt đầu nhanh](#bắt-đầu-nhanh)).

## Cài đặt

```bash
# chạy bằng PyTorch (student + teacher); hoặc: uv pip install "donglaotts[torch]"
pip install "donglaotts[torch]"
# chỉ CPU, KHÔNG cần PyTorch (ONNX runtime, khoảng 220 MB khi cài)
pip install "donglaotts[onnx]"
pip install "donglaotts[rust]"    # runtime Rust trên CPU (GGUF), không cần PyTorch
pip install "donglaotts[serve]"   # giao diện web + REST API (đã gồm PyTorch + ONNX Runtime)
pip install "donglaotts[all]"     # tất cả: torch, onnx, serve, export, công cụ dữ liệu
uvx --from "donglaotts[serve]" donglaotts serve    # chạy không cần cài (uv)
uv add "donglaotts[torch]"                          # thêm vào dự án uv
# bản mới nhất từ git
pip install "donglaotts[torch] @ git+https://github.com/DongLaoAI/donglao-tts"
```

Python ≥ 3.10. Gói lõi rất nhẹ, chỉ gồm numpy, soundfile và sea-g2p (phoneme, CLI, tải weight, wrapper C++); phần chạy mô hình là extra.
Cài extra không nâng cấp PyTorch bạn đã có (chỉ cần ≥ 2.5):

| Extra | Thêm | Dùng cho |
|---|---|---|
| `torch` | PyTorch, safetensors, pydantic, pyyaml | `DongLaoTTS` (GPU hoặc CPU), student và teacher |
| `onnx` | onnxruntime | `OnnxTTS`, CPU, không cần PyTorch |
| `serve` | `torch` + FastAPI, uvicorn, `onnxruntime` | `donglaotts serve` |
| `export` | `torch` + typer, onnx | `donglaotts export`, `export-onnx` |
| `data` | `torch` + typer, transformers, torchaudio, scipy, sphn | `donglaotts align / pack / phonemize`, dữ liệu huấn luyện |
| `dev` | `all` + pytest, ruff | đóng góp mã nguồn |

Nên có GPU khi chạy PyTorch; student vẫn chạy được trên CPU. Triển khai chỉ CPU thì dùng bản ONNX hoặc GGUF (xem [Định dạng](#định-dạng)).

## Bắt đầu nhanh

Weight được **tự tải từ Hugging Face** ở lần chạy đầu và lưu cache. Mỗi định dạng là một repo riêng, bạn chỉ tải định dạng mình dùng:

| Định dạng | Cài | Repo tải về | Dùng khi |
|---|---|---|---|
| PyTorch | `pip install "donglaotts[torch]"` | `DongLao/DongLao-TTS-v1` | có GPU, cần chất lượng cao nhất (student và teacher) |
| ONNX | `pip install "donglaotts[onnx]"` | `DongLao/DongLao-TTS-v1-onnx` | chỉ có CPU, không muốn cài PyTorch |
| GGUF | `pip install "donglaotts[onnx]"` + build C++ | `DongLao/DongLao-TTS-v1-f16-gguf` (hoặc `q8_0`, `f32`) | nhẹ nhất, chạy runtime C++ |
| GGUF (Rust) | `pip install "donglaotts[rust]"` | `DongLao/DongLao-TTS-v1-f16-gguf` (hoặc `q8_0`, `f32`) | chỉ có CPU, không cần PyTorch, không phải biên dịch |

### Dòng lệnh

```bash
donglaotts say "Xin chào các bạn, hôm nay trời đẹp quá. Let's test the meeting at nine." \
    --voice bich-tinh --weights DongLao/DongLao-TTS-v1 --out hello.wav
# ONNX, không dùng PyTorch
donglaotts say "Xin chào các bạn." --voice bich-tinh \
    --weights DongLao/DongLao-TTS-v1-onnx --out hello.wav
```

`--voice` là id của một giọng có sẵn (ví dụ `bich-tinh`, xem [Giọng có sẵn](#giọng-có-sẵn-không-cần-ghi-âm)) hoặc file âm thanh sạch dài 3–10 giây của bạn
(dùng tối đa 5 giây, cắt ở chỗ ngắt nghỉ). Thêm `--variant teacher` để có chất lượng tốt nhất (PyTorch, xem bên dưới cách tải teacher).

Muốn tải trước để chạy offline:

```bash
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch,onnx          # chỉ student
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch --variants student,teacher   # thêm teacher
donglaotts say "Xin chào." --voice bich-tinh --weights weights/v1 --out a.wav                    # PyTorch
donglaotts say "Xin chào." --voice bich-tinh --weights weights/v1 --backend onnx --out a.wav     # ONNX
```

Mặc định chỉ tải student; muốn chạy `--variant teacher` thì phải tải teacher như trên. Bản ONNX chỉ có student. GGUF dùng qua Python (xem bên dưới).

### Python

Mỗi định dạng dưới đây có **hai ví dụ chạy được ngay**, copy nguyên đoạn là chạy:
- **Giọng có sẵn:** dùng giọng `bich-tinh` (danh sách đầy đủ ở [Giọng có sẵn](#giọng-có-sẵn-không-cần-ghi-âm)).
- **Giọng của bạn (voice cloning):** nhân bản giọng từ một file ghi âm sạch (wav/flac/ogg) dài 3–10 giây; mô hình dùng tối đa 5 giây, cắt ở chỗ ngắt nghỉ.

Chọn một định dạng. Weight tự tải từ Hugging Face ở lần chạy đầu.

#### A. PyTorch (GPU hoặc CPU)

*Giọng có sẵn:*

```python
from donglaotts import DongLaoTTS

# 1. Nạp mô hình. Muốn chất lượng cao nhất, thêm: variant="teacher"
tts = DongLaoTTS.from_pretrained("DongLao/DongLao-TTS-v1")

# 2. Chọn giọng có sẵn.
voice = DongLaoTTS.load_voice("bich-tinh")

# 3. Tạo giọng nói. Cùng seed thì cho ra cùng kết quả.
out = tts.synthesize("Xin chào, đây là DongLao-TTS.", voice, seed=0)

# 4. Lưu file. (out.audio là mảng numpy, out.sample_rate = 24000)
out.save("hello.wav")
```

*Giọng của bạn (voice cloning):*

```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("DongLao/DongLao-TTS-v1")

# 1. Mã hóa giọng từ file ghi âm của bạn.
voice = tts.encode_voice("giong_cua_toi.wav")

# 2. (Tùy chọn) Lưu lại để lần sau khỏi mã hóa lại.
tts.save_voice("me.npy", voice)
# lần sau: voice = DongLaoTTS.load_voice("me.npy")

# 3. Đọc bằng giọng của bạn.
tts.synthesize("Xin chào, đây là giọng của tôi.", voice, seed=0).save("clone.wav")
```

#### B. ONNX (chỉ CPU, không cần PyTorch)

*Giọng có sẵn:*

```python
from donglaotts.onnx import OnnxTTS

# 1. Nạp mô hình. Lần đầu tự tải (464 MiB).
tts = OnnxTTS.from_pretrained("DongLao/DongLao-TTS-v1-onnx")

# 2. Chọn giọng có sẵn.
voice = OnnxTTS.load_voice("bich-tinh")

# 3. Tạo giọng nói. Câu dài tự được tách câu. Kết quả: mảng numpy float32, 24 kHz.
wav = tts.synthesize_long("Xin chào, đây là DongLao-TTS.", voice, seed=0)

# 4. Lưu file.
tts.save("hello.wav", wav)
```

*Giọng của bạn (voice cloning):*

```python
from donglaotts.onnx import OnnxTTS

tts = OnnxTTS.from_pretrained("DongLao/DongLao-TTS-v1-onnx")

# 1. Mã hóa giọng từ file ghi âm của bạn.
voice = tts.encode_voice("giong_cua_toi.wav")

# 2. (Tùy chọn) Lưu lại để lần sau khỏi mã hóa lại.
OnnxTTS.save_voice("me.npy", voice)
# lần sau: voice = OnnxTTS.load_voice("me.npy")

# 3. Đọc bằng giọng của bạn.
wav = tts.synthesize_long("Xin chào, đây là giọng của tôi.", voice, seed=0)
tts.save("clone.wav", wav)
```

#### C. GGUF (runtime C++, nhẹ nhất)

Build runtime C++ một lần (cần cmake và trình biên dịch C++17). Bản GGUF không có bộ mã hóa giọng riêng, nên voice cloning dùng thêm 3 file encoder nhỏ của repo ONNX (khoảng 312 MiB, không cần PyTorch), nhờ `pip install "donglaotts[onnx]"`:

```bash
git clone https://github.com/DongLaoAI/donglao-tts
cd donglao-tts/cpp && tools/build.sh native && cd ../..
pip install "donglaotts[onnx]"
```

*Giọng có sẵn:*

```python
import sys

import soundfile as sf
from donglaotts.hub import snapshot_download
from donglaotts.voices import load_builtin

# 1. Tải model GGUF (77 MiB; bản q8_0 nhỏ hơn: 60 MiB). Lần sau dùng lại từ cache.
model = snapshot_download("DongLao/DongLao-TTS-v1-f16-gguf")

# 2. Nạp mô hình bằng wrapper C++ trong repo vừa clone.
sys.path.insert(0, "donglao-tts/cpp/tools")
from dtts_py import CppTTS

tts = CppTTS(
    f"{model}/student-f16.gguf",
    lib="donglao-tts/cpp/build-native/libdtts_c.so",
    vocab=f"{model}/phonemes.json",
)

# 3. Tạo giọng nói bằng giọng có sẵn. Trả về (mảng âm thanh, thông tin).
wav, info = tts.synthesize("Xin chào, đây là DongLao-TTS.", load_builtin("bich-tinh"), seed=0)

# 4. Lưu file.
sf.write("hello.wav", wav, tts.sample_rate)
```

*Giọng của bạn (voice cloning):*

```python
import sys

import numpy as np
import soundfile as sf
from donglaotts.hub import snapshot_download
from donglaotts.onnx import VoiceEncoder

# 1. Nạp mô hình GGUF (như ví dụ trên).
model = snapshot_download("DongLao/DongLao-TTS-v1-f16-gguf")
sys.path.insert(0, "donglao-tts/cpp/tools")
from dtts_py import CppTTS

tts = CppTTS(
    f"{model}/student-f16.gguf",
    lib="donglao-tts/cpp/build-native/libdtts_c.so",
    vocab=f"{model}/phonemes.json",
)

# 2. Mã hóa giọng từ file ghi âm bằng encoder ONNX (chỉ tải 3 file nhỏ, không cần PyTorch).
encoder = VoiceEncoder.from_pretrained("DongLao/DongLao-TTS-v1-onnx")
voice = encoder.encode("giong_cua_toi.wav")

# 3. (Tùy chọn) Lưu lại để lần sau khỏi mã hóa lại: np.save("me.npy", voice), rồi voice = np.load("me.npy")
np.save("me.npy", voice)

# 4. Đọc bằng giọng của bạn.
wav, info = tts.synthesize("Xin chào, đây là giọng của tôi.", voice, seed=0)
sf.write("clone.wav", wav, tts.sample_rate)
```

#### D. GGUF (runtime Rust, không phải biên dịch)

Cùng các file GGUF, chạy từ wheel có sẵn, có voice cloning và streaming. Chi tiết: [rust/python/README.md](rust/python/README.md).

```bash
pip install "donglaotts[rust]"      # giống như: pip install donglaotts-rs
```

```python
from donglaotts_rs import RustTTS, save_voice

tts = RustTTS.from_pretrained()     # model f16 (77 MiB), chỉ tải một lần

# Giọng có sẵn
tts.synthesize("Xin chào, đây là DongLao-TTS.", "bich-tinh", seed=0).save("hello.wav")

# Giọng của bạn: lần đầu tải codec (374 MB)
voice = tts.clone_voice("giong_cua_toi.wav")
save_voice("me.npy", voice)         # lần sau: truyền "me.npy" làm giọng
tts.synthesize("Xin chào, đây là giọng của tôi.", voice, seed=0).save("clone.wav")
```

Chi tiết từng định dạng: [Định dạng](#định-dạng) và [docs/vi/FORMATS.md](docs/vi/FORMATS.md).

### Giọng có sẵn (không cần ghi âm)

Đi kèm gói có **655 giọng tổng hợp** (không phải người thật): tiếng Việt (nữ và nam; giọng Bắc, Trung, Nam) và tiếng Anh. Chỉ cần truyền **`id`** của giọng (ví dụ `bich-tinh`): không cần tiền tố hay file. Nếu thư mục hiện tại có file trùng tên thì file đó được ưu tiên.

| Ngôn ngữ | Giới tính | Vùng miền | Số giọng | Ví dụ id |
|---|---|---|---|---|
| Tiếng Việt | Nữ | Bắc | 170 | `anh-tram`, `binh-ngoc`, `bich-dung` |
| Tiếng Việt | Nữ | Trung | 5 | `ha-ly`, `mi-may`, `nghi-khoi` |
| Tiếng Việt | Nữ | Nam | 77 | `an-duyen`, `an-nhan`, `an-van` |
| Tiếng Việt | Nữ | chưa gán | 59 | `binh-thao`, `bach-cuc`, `bao-ly` |
| Tiếng Việt | Nam | Bắc | 164 | `an-hoang`, `an-dat`, `anh-hien` |
| Tiếng Việt | Nam | Trung | 7 | `chi-uy`, `dan-nhuan`, `khoi-vi` |
| Tiếng Việt | Nam | Nam | 87 | `anh-trung`, `bach-dung`, `binh-hau` |
| Tiếng Việt | Nam | chưa gán | 42 | `bach-tuong`, `binh-luc`, `bao-nhat` |
| Tiếng Anh | Nữ | - | 15 | `bella-irwin`, `ella-fischer`, `fiona-palmer` |
| Tiếng Anh | Nam | - | 29 | `caleb-chase`, `declan-dawson`, `dylan-harper` |

```bash
donglaotts voices                                   # liệt kê: id, tên, giới tính, ngôn ngữ, vùng miền (655 dòng)
donglaotts voices --lang vi --gender female --region bac     # lọc: --lang vi|en  --gender female|male  --region bac|trung|nam
donglaotts say "Xin chào các bạn." --voice bich-tinh --out hello.wav
```
```python
# `tts` là mô hình đã nạp ở mục Python phía trên.
# Xem danh sách giọng có sẵn (id, name, gender, lang, region, desc):
from donglaotts.voices import voices
print([v["id"] for v in voices() if v["lang"] == "vi" and v["gender"] == "male"][:5])

# Dùng một giọng bằng id (OnnxTTS.load_voice dùng y như vậy):
voice = DongLaoTTS.load_voice("bich-tinh")
tts.synthesize("Xin chào các bạn.", voice, seed=0).save("hello.wav")
```
Giao diện web liệt kê các giọng này kèm tìm kiếm, bộ lọc (giới tính, vùng miền, ngôn ngữ) và nút ▶ nghe thử từng giọng; danh sách đầy đủ ở [voices.json](src/donglaotts/voices/voices.json).

### Python: streaming, batch, batch + streaming

Ba cách đọc, từ ít đến nhiều câu. Các ví dụ dùng `tts` và `voice` đã tạo ở mục Python phía trên (PyTorch hoặc ONNX).

**Streaming: nghe ngay khi âm thanh đầu tiên vừa sinh ra**, không đợi cả câu xong.

```python
pieces = []
for piece in tts.stream("Nghe ngay khi vừa có âm thanh.", voice, seed=0):
    # Mỗi piece là một đoạn âm thanh ngắn (mảng float32, 24 kHz).
    # Đưa nó vào trình phát của bạn ở đây; ví dụ này chỉ gom lại.
    pieces.append(piece)
```

**Batch: nhiều câu trong một lượt** (cho thông lượng cao nhất, nhất là trên GPU).

```python
outs = tts.synthesize_batch(["Câu thứ nhất.", "Câu thứ hai."], voice, seed=0)

# Kết quả là danh sách, đúng thứ tự câu.
outs[0].save("a.wav")
outs[1].save("b.wav")
```

**Batch + streaming: nhiều câu một lượt, câu nào xong âm thanh nào thì trả ngay.**

```python
texts = ["Vâng.", "Hôm nay trời đẹp, chúng ta cùng đi dạo nhé."]
audio = {i: [] for i in range(len(texts))}   # gom các đoạn theo từng câu

for i, piece, last in tts.stream_batch(texts, voice, seed=0):
    # i: đây là câu thứ mấy.  last: True khi câu i đã đọc xong.
    audio[i].append(piece)
```

Câu ngắn xong sớm và được trả ngay, không phải chờ câu dài nhất trong batch. `OnnxTTS` có đủ ba lệnh gọi này
(`stream`, `synthesize_batch`, `stream_batch`; xem [model card ONNX](https://huggingface.co/DongLao/DongLao-TTS-v1-onnx) và [docs/vi/FORMATS.md](docs/vi/FORMATS.md)).
Độ trễ và thông lượng đã đo: [docs/bench/bench_stream_batch.json](docs/bench/bench_stream_batch.json).

### Sửa phát âm (từ điển JSON, áp dụng mọi lần chạy)

Văn bản được chuyển thành phoneme bằng [sea-g2p](https://github.com/pnnbao97/sea-g2p). Từ nào đọc sai (từ viết tắt, tên riêng, từ nước ngoài), ghi cách đọc đúng vào một file JSON; nó được áp dụng ở **mọi lần chạy** (Python, dòng lệnh, server, giao diện web) mà không phải sửa code.

**Bước 1. Tạo `lexicon.json`** trong thư mục đang chạy (hoặc trỏ tới file khác bằng biến môi trường `DONGLAOTTS_LEXICON`, tuỳ chọn `--lexicon` của `say` và `serve`):

```json
{
  "zalo": "da lô",
  "signal": "sig nal",
  "OTP": "/ˈoʊ tˈiː pˈiː/"
}
```

- Giá trị **không có dấu `/`** là chữ thay thế: `zalo` được đọc như `da lô` (số và từ tiếng Anh trong đó vẫn được chuẩn hóa như bình thường). Đây là cách dễ nhất, thử trước.
- Giá trị **nằm giữa hai dấu `/`** là phoneme dùng đúng cho từ đó. Dùng khi viết lại chữ vẫn chưa ra âm mong muốn.
- Khóa là từ hoặc cụm từ, khớp nguyên từ, không phân biệt hoa thường. Sửa file xong là áp dụng ở câu tiếp theo, không cần chạy lại server.

**Bước 2. Đọc thử, rồi chỉnh tiếp nếu cần.** `donglaotts phonemes` in cách mô hình sẽ đọc (đã tính từ điển):

```bash
donglaotts phonemes "Mã OTP của bạn là 123456, vui lòng tải ứng dụng Zalo."
# mˈaː5 ˈo t̪ˈe fˈe kˌuə4 ... zˈɑːloʊ.        <- trước khi có từ điển: "OTP" đọc từng chữ cái, "Zalo" đọc kiểu Anh
# mˈaː5 ˈoʊ tˈiː pˈiː kˌuə4 ... zˈaː lˈo.     <- sau khi có từ điển
```

Muốn biết phoneme của một cách đọc khác để dán vào giữa hai dấu `/`: cho sea-g2p đọc một cách viết khác của chính từ đó, ví dụ `donglaotts phonemes "oh tee pee" --lang en` ra `ˈoʊ tˈiː pˈiː`, `donglaotts phonemes "da lô"` ra `zˈaː lˈo`.

**Bước 3. Dùng trong code.** Mỗi ví dụ dưới đây chạy nguyên khối: tự tạo `lexicon.json`, đọc cùng một câu **không có** và **có** từ điển, lưu hai file `truoc.wav` và `sau.wav` để bạn nghe so sánh (cùng `seed`, nên khác biệt chỉ đến từ từ điển).

*PyTorch:*

```python
import json

from donglaotts import DongLaoTTS, set_lexicon

TEXT = "Mã OTP của bạn là 123456, vui lòng tải ứng dụng Zalo."

# 1. Tạo từ điển (hoặc tự soạn file lexicon.json bằng trình soạn thảo).
with open("lexicon.json", "w", encoding="utf-8") as f:
    json.dump({"zalo": "da lô", "OTP": "/ˈoʊ tˈiː pˈiː/"}, f, ensure_ascii=False, indent=2)

# 2. Nạp mô hình và giọng.
tts = DongLaoTTS.from_pretrained("DongLao/DongLao-TTS-v1")
voice = DongLaoTTS.load_voice("bich-tinh")

# 3. Đọc khi KHÔNG có từ điển (set_lexicon({}) tắt từ điển).
set_lexicon({})
tts.synthesize(TEXT, voice, seed=0).save("truoc.wav")

# 4. Đọc khi CÓ từ điển. Cùng seed, chỉ khác cách đọc "OTP" và "Zalo".
set_lexicon("lexicon.json")
tts.synthesize(TEXT, voice, seed=0).save("sau.wav")
```

*ONNX:*

```python
import json

from donglaotts import set_lexicon
from donglaotts.onnx import OnnxTTS

TEXT = "Mã OTP của bạn là 123456, vui lòng tải ứng dụng Zalo."

# 1. Tạo từ điển.
with open("lexicon.json", "w", encoding="utf-8") as f:
    json.dump({"zalo": "da lô", "OTP": "/ˈoʊ tˈiː pˈiː/"}, f, ensure_ascii=False, indent=2)

# 2. Nạp mô hình và giọng.
tts = OnnxTTS.from_pretrained("DongLao/DongLao-TTS-v1-onnx")
voice = OnnxTTS.load_voice("bich-tinh")

# 3. Không có từ điển.
set_lexicon({})
tts.save("truoc.wav", tts.synthesize_long(TEXT, voice, seed=0))

# 4. Có từ điển.
set_lexicon("lexicon.json")
tts.save("sau.wav", tts.synthesize_long(TEXT, voice, seed=0))
```

*GGUF* (cần build runtime C++ như mục C ở trên):

```python
import json
import sys

import soundfile as sf
from donglaotts import set_lexicon
from donglaotts.hub import snapshot_download
from donglaotts.voices import load_builtin

TEXT = "Mã OTP của bạn là 123456, vui lòng tải ứng dụng Zalo."

# 1. Tạo từ điển.
with open("lexicon.json", "w", encoding="utf-8") as f:
    json.dump({"zalo": "da lô", "OTP": "/ˈoʊ tˈiː pˈiː/"}, f, ensure_ascii=False, indent=2)

# 2. Nạp mô hình GGUF và giọng (như ví dụ ở mục C).
model = snapshot_download("DongLao/DongLao-TTS-v1-f16-gguf")
sys.path.insert(0, "donglao-tts/cpp/tools")
from dtts_py import CppTTS

tts = CppTTS(
    f"{model}/student-f16.gguf",
    lib="donglao-tts/cpp/build-native/libdtts_c.so",
    vocab=f"{model}/phonemes.json",
)
voice = load_builtin("bich-tinh")

# 3. Không có từ điển.
set_lexicon({})
wav, _ = tts.synthesize(TEXT, voice, seed=0)
sf.write("truoc.wav", wav, tts.sample_rate)

# 4. Có từ điển.
set_lexicon("lexicon.json")
wav, _ = tts.synthesize(TEXT, voice, seed=0)
sf.write("sau.wav", wav, tts.sample_rate)
```

Nếu bạn không gọi `set_lexicon`, mô hình tự dùng `lexicon.json` trong thư mục đang chạy (hoặc file ở `DONGLAOTTS_LEXICON`). `set_lexicon` chỉ cần khi file nằm chỗ khác hoặc muốn nạp từ `dict` trong code: `set_lexicon({"zalo": "da lô"})`; `set_lexicon(None)` quay về mặc định. Gọi nó **trước** khi tạo giọng nói.

**Dòng lệnh và server** dùng cùng file này:

```bash
donglaotts say "Mã OTP của bạn là 123456, vui lòng tải ứng dụng Zalo." --voice bich-tinh --lexicon lexicon.json --out sau.wav
donglaotts serve --lexicon lexicon.json
```

Từ điển áp dụng cho `say`, `synthesize`, `stream`, ONNX, GGUF, server và `phonemize()`. Công cụ dữ liệu huấn luyện không dùng nó.
Trong giao diện web: **Cấu hình → Từ điển phát âm** (thêm, xóa, lưu; lưu vào chính file này). REST: `GET` / `PUT /api/lexicon`.

**Cách đọc ký hiệu khi viết phoneme**
- `ˈ` nhấn chính, `ˌ` nhấn phụ, `ː` âm dài; dấu cách ngăn các âm tiết/từ, dấu câu (`,` `.`) tạo chỗ ngắt nghỉ.
- Thanh điệu tiếng Việt (ví dụ với "ma"): ngang `mˈaː`, huyền `mˌaː2`, hỏi `mˈaː4`, ngã `mˈaː5`, nặng `mˈaː6`, sắc `mˈaːɜ`. Muốn đổi "mã" thành "má" thì dùng `mˈaːɜ` thay cho `mˈaː5`.
- Chỉ dùng các ký hiệu có trong kết quả của `phonemize` (bộ 73 ký hiệu). Ký hiệu lạ bị bỏ qua và có cảnh báo trong log.
- Viết càng ít càng tốt: chỉ phoneme cho đúng từ sai, phần còn lại vẫn do sea-g2p đọc.

<details>
<summary>Nâng cao: đưa thẳng một chuỗi phoneme cho mô hình</summary>

Khi muốn kiểm soát cả câu, bọc chuỗi phoneme bằng `Phonemes(...)`: nó được đọc nguyên văn (không từ điển, không chuẩn hóa, không tách câu, không tự thêm dấu chấm); một giá trị là một phát ngôn dài tối đa khoảng 20 s.

```python
from donglaotts import Phonemes, phonemize

# 1. Lấy phoneme của câu, rồi sửa tay chuỗi này (ví dụ đổi một từ).
ph = str(phonemize("Mã OTP của bạn là 123456."))

# 2. Đưa nguyên chuỗi phoneme vào mô hình, bọc bằng Phonemes(...).
tts.synthesize(Phonemes(ph), voice, seed=0).save("fixed.wav")
```

Dùng được với `synthesize`, `stream`, `synthesize_batch`, `stream_batch`, `OnnxTTS` và `CppTTS.synthesize_phonemes`. Dòng lệnh: `donglaotts say "<phoneme>" --voice bich-tinh --phonemes`. REST: `POST /api/tts` với `phonemes=true` và chuỗi phoneme làm `text`.
</details>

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
| student (GGUF f16 / q8_0 / f32) | `DongLao-TTS-v1-<độ chính xác>-gguf`, 60-152 MiB | runtime C++ (xem "GGUF trong giao diện web" bên dưới); f16 được đánh dấu **Đề xuất** |

Clone giọng từ file ghi âm của bạn bằng model GGUF sẽ tải thêm 3 file encoder nhỏ của repo ONNX (khoảng 312 MiB); giọng có sẵn thì không cần gì.

```bash
# chỉ model ONNX
donglaotts serve --variants onnx
# thư mục cục bộ tạo bởi `donglaotts download`
donglaotts serve --weights weights/v1
donglaotts serve --port 9000 --device cpu                 # đổi cổng / ép chạy CPU
donglaotts serve --api-key $KEY --host 0.0.0.0            # mở cho cả mạng: luôn đặt key
```

**Trang mở ngay, lúc khởi động không tải gì.** Model được tải (nếu chưa có trên đĩa) và nạp ở nền khi bạn chọn nó trong ô **Mô hình**, hoặc khi bấm Tạo giọng nói lần đầu; dòng trạng thái hiện "Đang tải mô hình…" / "Đang nạp mô hình…", tiến trình tải in ở terminal. Thêm `--preload` để nạp model đầu tiên trước khi trang mở. Dừng server bằng Ctrl+C.
Giao diện web (Việt/Anh, sáng/tối) cho phép chọn giọng có sẵn hoặc clone giọng (tải lên, ghi âm), chọn ngôn ngữ, mô hình, tần số lấy mẫu (24 kHz, hoặc 48 kHz khi cài `pip install "donglaotts[sr]"`), tốc độ, cao độ, âm lượng, khoảng nghỉ giữa các câu và đoạn (thanh trượt hoặc nhập số), tạo và nghe kèm dạng sóng, tải về; ngoài ra có lịch sử, quản lý giọng đã lưu, từ điển phát âm và thông tin thiết bị, bộ nhớ đang dùng.

<a id="gguf-trong-giao-dien-web"></a>
**GGUF trong giao diện web.** Ba model GGUF chỉ hiện trong ô **Mô hình** khi tìm thấy runtime C++ (`libdtts_c.so` + `tools/dtts_py.py`), theo thứ tự: `$DONGLAOTTS_CPP`, thư mục `cpp/` của mã nguồn, rồi `~/.cache/donglaotts/cpp` (`$DONGLAOTTS_HOME/cpp`). `pip install` thông thường không có thư mục `cpp/`, nên dùng một trong hai cách:

```bash
# từ mã nguồn: cài gói, build runtime vào ~/.cache/donglaotts/cpp, tải đủ mọi model
sudo apt install -y python3-venv cmake build-essential        # một lần (máy mới: chạy `apt-get update` trước)
make install-server                                          # = bash scripts/install_server.sh
donglaotts serve --weights weights/v1

# hoặc build một lần, cài wheel ở máy nào cũng được
bash scripts/build_artifacts.sh artifacts     # artifacts/donglaotts-*.whl + artifacts/donglaotts-runtime-x86-avx2-linux-<arch>.tar.gz
pip install "artifacts/donglaotts-1.1.0-py3-none-any.whl[serve]"
mkdir -p ~/.cache/donglaotts/cpp && tar -C ~/.cache/donglaotts/cpp -xzf artifacts/donglaotts-runtime-*.tar.gz
donglaotts serve
```

Gói runtime build cho `x86-avx2` (CPU Haswell / Zen 1 trở lên); `tools/build.sh native` tối ưu theo máy build và có thể lỗi "illegal instruction" trên máy khác. `--variants gguf-f16` khi chưa có runtime sẽ dừng kèm thông báo nói rõ điều đó.

**Kiểm tra bản cài như một máy mới** (không dùng gì từ mã nguồn): `bash scripts/build_artifacts.sh /tmp/dist && bash scripts/test_wheel.sh /tmp/dist` cài wheel vào virtualenv mới với cache model trống, chạy server và tạo giọng bằng từng model (`scripts/smoke_test_server.sh [URL]` làm phần cuối cho server đang chạy). `bash scripts/test_in_docker.sh [ubuntu:22.04 debian:12 ...]` build một lần rồi test đúng các file đó trong container sạch.

<table>
<tr>
<td width="50%"><img src="assets/screenshots/ui-dark-dictionary-vi.png" alt="Từ điển phát âm: sửa cách đọc từng từ, lưu vào lexicon.json"><br><sub>Từ điển phát âm: sửa cách đọc từng từ, lưu vào lexicon.json</sub></td>
<td width="50%"><img src="assets/screenshots/ui-dark-history-vi.png" alt="Lịch sử: mọi lần tạo được lưu trên máy chủ, nghe lại hoặc tải về bất cứ lúc nào"><br><sub>Lịch sử: mọi lần tạo được lưu trên máy chủ, nghe lại hoặc tải về bất cứ lúc nào</sub></td>
</tr>
</table>

**Server lưu gì trên máy bạn** (mọi thứ nằm trong thư mục bạn chạy `donglaotts serve`, không gửi đi đâu):
- `voices/`: các giọng bạn đã lưu (kèm cache prompt đã mã hóa, `voices/_latents/`). Đổi bằng `--voices-dir`.
- `outputs/`: **mọi audio đã tạo** cùng văn bản và cấu hình, để lịch sử còn nguyên sau khi khởi động lại. Giữ tối đa 1000 mục (`--max-outputs`), tắt bằng `--outputs-dir ""`. Văn bản người dùng nhập nằm trong đó, nên đừng để thư mục này công khai.
- `lexicon.json`: từ điển phát âm (`--lexicon`).
Chi tiết API: [docs/API.md](docs/API.md) (tài liệu tương tác ở `/docs`).

### Đổi cổng và địa chỉ truy cập

Mặc định server chỉ nhận kết nối từ **chính máy chạy nó** (`127.0.0.1`, cổng `8000`). Đổi bằng hai tùy chọn:

| Tùy chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `--port` | `8000` | Cổng lắng nghe. Đổi khi cổng đã bị chương trình khác dùng. |
| `--host` | `127.0.0.1` | Địa chỉ mạng mà server gắn vào: `127.0.0.1` (chỉ máy này), `0.0.0.0` (mọi card mạng, máy khác trong mạng LAN truy cập được), hoặc một IP cụ thể của máy (ví dụ `192.168.1.20`). |

```bash
donglaotts serve --port 9000                                         # máy này, cổng 9000: http://127.0.0.1:9000
donglaotts serve --host 0.0.0.0 --port 9000 --api-key "$KEY"         # cả mạng LAN
donglaotts serve --host 192.168.1.20 --api-key "$KEY"                # chỉ qua IP này
```

Máy khác mở `http://<IP-của-máy-chạy-server>:<cổng>` (xem IP bằng `hostname -I` trên Linux, `ipconfig` trên Windows), và gọi API với header `Authorization: Bearer $KEY`. Nhớ mở cổng trên tường lửa nếu cần. Cũng đặt được key bằng biến môi trường `DONGLAOTTS_API_KEY`.

> **Bảo mật:** `0.0.0.0` hoặc IP mạng khiến bất kỳ ai trong mạng đều dùng được server (tạo giọng, tải/xóa giọng đã lưu, đọc lịch sử trong `outputs/`). Luôn đặt `--api-key`; không có key thì server chỉ in cảnh báo chứ không từ chối chạy. Không đưa server ra Internet trực tiếp: đặt sau reverse proxy có HTTPS.

## Định dạng

Mỗi định dạng và độ chính xác là **một repo Hugging Face riêng**, bạn chỉ tải thứ cần dùng:

| Repo | Nội dung | Dùng cho |
|---|---|---|
| `DongLao/DongLao-TTS-v1` | PyTorch student + teacher (safetensors fp32/bf16), checkpoint huấn luyện, codec, phonemes | GPU/CPU, server, batch, tiếp tục, chưng cất |
| `DongLao/DongLao-TTS-v1-onnx` | student ONNX (+ encoder, decoder streaming) | CPU với ONNX Runtime, không cần PyTorch |
| `DongLao/DongLao-TTS-v1-f32-gguf` / `-f16-gguf` / `-q8_0-gguf` | student GGUF, 152 / 77 / 60 MiB | runtime C++ trong [cpp/](cpp/), RTF 0,036-0,043 trên 4 luồng CPU, RAM 87-178 MiB |
| [`DongLao/DongLao-TTS-v2`](https://huggingface.co/DongLao/DongLao-TTS-v2) | v2: PyTorch student + teacher, codec, speaker encoder | GPU/CPU, server, batch |
| [`DongLao/DongLao-TTS-v2-onnx`](https://huggingface.co/DongLao/DongLao-TTS-v2-onnx) | v2: student ONNX | CPU với ONNX Runtime, không cần PyTorch |
| [`-v2-f32-gguf`](https://huggingface.co/DongLao/DongLao-TTS-v2-f32-gguf) / [`-v2-f16-gguf`](https://huggingface.co/DongLao/DongLao-TTS-v2-f16-gguf) / [`-v2-q8_0-gguf`](https://huggingface.co/DongLao/DongLao-TTS-v2-q8_0-gguf) | v2: student GGUF | runtime C++ / Rust |

```bash
# -> weights/v1/{pytorch,onnx/student,gguf/student}
donglaotts download DongLao/DongLao-TTS-v1 --formats pytorch,onnx,f16-gguf
# ONNX
python -m donglaotts.onnx --model weights/v1/onnx/student --ref giong_cua_toi.wav --text "Xin chào"
# GGUF
cd cpp && tools/build.sh native && build-native/dtts_cli --model ../weights/v1/gguf/student/student-f16.gguf --voice voice.npy --phonemes-file lines.txt
```
Tự xuất từ checkpoint của bạn: `scripts/export_formats.sh weights/v1`; tạo thư mục upload cho từng repo: `python scripts/prepare_hf.py --owner TEN_CUA_BAN`.
File âm thanh mẫu (giọng tham chiếu từ tập huấn luyện -> giọng clone, tiếng Việt / tiếng Anh / trộn), và mất mát chất lượng f16/q8_0 có trong model card của từng repo; bảng tốc độ, RAM và VRAM ở mục [Benchmark hiệu năng](#benchmark-hiệu-năng) bên dưới. Chi tiết: [docs/vi/FORMATS.md](docs/vi/FORMATS.md).

## Trường hợp sử dụng

- **Voicebot và lời nhắc thoại:** streaming độ trễ thấp ngay trên CPU, thuật ngữ Việt và Anh trong cùng một câu.
- **Sách nói, lồng tiếng video, e-learning:** văn bản dài được tách câu với khoảng nghỉ theo dấu câu; có chế độ theo lô cho khối lượng lớn.
- **Trợ lý cục bộ, chạy trên thiết bị:** bản GGUF chạy trong khoảng 87-178 MiB RAM, không cần GPU, không cần mạng sau khi đã tải.
- **Sản phẩm song ngữ:** thông báo, ứng dụng, trò chơi trộn tiếng Việt và tiếng Anh.

Chỉ clone giọng bạn có quyền sử dụng và nêu rõ đó là âm thanh tổng hợp (xem [Giới hạn và sử dụng có trách nhiệm](#giới-hạn-và-sử-dụng-có-trách-nhiệm)).

## Dữ liệu huấn luyện

Weights đã phát hành chỉ được huấn luyện trên ba bộ dữ liệu sau (xem [NOTICE](NOTICE) và các model card):

| Bộ dữ liệu | Ngôn ngữ | Giấy phép |
|---|---|---|
| [DongLaoAudio-Vi-5000h](https://huggingface.co/DongLao/DongLaoAudio-Vi-5000h) | Tiếng Việt | Apache-2.0 |
| [DongLaoAudio-Vi-En-2000h](https://huggingface.co/DongLao/DongLaoAudio-Vi-En-2000h) | Tiếng Việt + tiếng Anh | CC BY 4.0 |
| [HiFiTTS-2](https://huggingface.co/datasets/nvidia/hifitts-2) (NVIDIA, bên thứ ba; [arXiv 2506.04152](https://arxiv.org/abs/2506.04152)) | Tiếng Anh | CC BY 4.0 |

## Kiến trúc

```
giọng mẫu ──codec.encode──► latent giọng [T,64] ─┐
văn bản ──sea-g2p──► phoneme ids ────────────────┼─► causal transformer ─► flow head ─► latent kế tiếp
                                                 │   (KV cache, streaming)  └► EOS head
latent [N,64] @ 12,5 Hz ──codec.decode──► sóng âm 24 kHz
```

Causal transformer đọc phoneme và giọng mẫu rồi dự đoán latent 64 chiều kế tiếp bằng flow-matching head; EOS head kết thúc câu; decoder codec dạng streaming biến latent thành âm thanh 24 kHz ngay khi phần lõi còn đang sinh.
`student` (6 lớp) được chưng cất từ `teacher` (24 lớp), đã gộp sẵn classifier-free guidance. Chi tiết: [docs/vi/ARCHITECTURE.md](docs/vi/ARCHITECTURE.md), [docs/vi/TRAINING.md](docs/vi/TRAINING.md), [docs/vi/FORMATS.md](docs/vi/FORMATS.md).

## Huấn luyện

Cần `pip install "donglaotts[all]"` (hoặc `[data]` cho align / pack / phonemize và `[export]` cho export).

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

## Câu hỏi thường gặp

**DongLao-TTS là gì?**
Mô hình text-to-speech tiếng Việt - Anh mã nguồn mở, có nhân bản giọng zero-shot, được xây dựng để chạy nhanh trên CPU. Xem [Thông số mô hình](#thông-số-mô-hình).

**Có chạy được trên CPU, không cần GPU không?**
Có. Bản ONNX và GGUF không cần GPU, không cần PyTorch; bản GGUF q8_0 tạo giọng nhanh gấp 27,6 lần thời gian thực trên 4 luồng CPU trong benchmark của chúng tôi ([Benchmark hiệu năng](#benchmark-hiệu-năng)).

**Có hỗ trợ nói lẫn Việt - Anh không?**
Có: một câu có thể trộn cả hai thứ tiếng ("Xin chào, let's start the meeting at nine"). Văn bản có chữ tiếng Việt được chuẩn hóa trước khi đọc; văn bản chỉ có chữ tiếng Anh được đọc nguyên văn ([Giới hạn](#giới-hạn-và-sử-dụng-có-trách-nhiệm)).

**Clone giọng từ 5 giây âm thanh được không?**
Được. Đưa một bản ghi sạch 3-10 giây (dùng tối đa 5 giây) làm giọng mẫu, hoặc chọn giọng có sẵn ([Bắt đầu nhanh](#bắt-đầu-nhanh)).

**Chạy hoàn toàn offline được không?**
Được, sau khi đã tải weights (`donglaotts download`, [Bắt đầu nhanh](#dòng-lệnh)). Server giữ mọi thứ trên máy của bạn.

**Cần bao nhiêu RAM?**
Khoảng 87-178 MiB với GGUF và khoảng 430 MiB với ONNX khi dùng giọng có sẵn hoặc giọng đã mã hóa; clone từ file ghi âm bằng GGUF còn nạp thêm encoder giọng ONNX khoảng 312 MiB ([Benchmark hiệu năng](#benchmark-hiệu-năng)).

**GGUF khác ONNX thế nào?**
Cả hai đều chạy trên CPU không cần PyTorch. GGUF dùng runtime C++ nhỏ trong [cpp/](cpp/) (ít bộ nhớ nhất và nhanh nhất trong benchmark của chúng tôi; có độ chính xác f32, f16, q8_0); ONNX chỉ cần `pip install "donglaotts[onnx]"` và có thêm suy luận theo lô ([Định dạng](#định-dạng)).

**Có streaming thời gian thực không?**
Có, với PyTorch, ONNX và GGUF; tiếng đầu tiên có sau một frame 80 ms (TTFA 19-38 ms trên CPU trong benchmark của chúng tôi) ([Python: streaming, batch](#python-streaming-batch-batch--streaming)).

**Có API tương thích OpenAI không?**
Có: `POST /v1/audio/speech` trên `donglaotts serve`, cùng với REST API và giao diện web ([Giao diện web và API](#giao-diện-web-và-api), [docs/vi/API.md](docs/vi/API.md)).

**Dùng những bộ dữ liệu nào để huấn luyện?**
[DongLaoAudio-Vi-5000h, DongLaoAudio-Vi-En-2000h và HiFiTTS-2](#dữ-liệu-huấn-luyện).

**Dùng cho mục đích thương mại được không?**
Mã nguồn và weights theo giấy phép MIT, cho phép dùng thương mại. Hãy giữ lại giấy phép và [NOTICE](NOTICE), tuân thủ giấy phép của các bộ dữ liệu, và chỉ dùng giọng bạn có quyền sử dụng. Đây không phải tư vấn pháp lý.

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [docs/vi/API.md](docs/vi/API.md) | REST API, endpoint tương thích OpenAI, ví dụ curl / Python |
| [docs/vi/FORMATS.md](docs/vi/FORMATS.md) | PyTorch / ONNX / GGUF, tối ưu CPU |
| [docs/vi/ARCHITECTURE.md](docs/vi/ARCHITECTURE.md) | kiến trúc mô hình và cấu trúc mã nguồn |
| [docs/vi/TRAINING.md](docs/vi/TRAINING.md), [docs/vi/DATA.md](docs/vi/DATA.md) | huấn luyện và chuẩn bị dữ liệu |
| [docs/vi/RELEASE.md](docs/vi/RELEASE.md) | phát hành lên Hugging Face và PyPI |
| [cpp/README.md](cpp/README.md) | runtime C++ / GGUF |
| [rust/README.md](rust/README.md) | runtime Rust / GGUF (một file thực thi, CPU) |
| [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) | thay đổi, đóng góp, báo lỗ hổng bảo mật |

## Giới hạn và sử dụng có trách nhiệm

- Giọng mẫu càng sạch càng tốt; mô hình không bền với nhiễu trong giọng mẫu.
- Văn bản có chữ cái tiếng Việt được chuẩn hóa trước khi đọc (số, ngày, đơn vị đọc thành chữ). Văn bản chỉ có chữ cái tiếng Anh thì đọc đúng như viết: hãy viết số, ngày tháng, từ viết tắt thành chữ (ví dụ `nine a m`, không phải `9 am`). Từ viết tắt đọc sai thì thêm vào [từ điển phát âm](#sửa-phát-âm-từ-điển-json-áp-dụng-mọi-lần-chạy).
- Mỗi câu tối đa 20 giây; văn bản dài được tự động tách từng câu, giữa các câu có khoảng nghỉ theo dấu câu (mặc định 400 ms sau câu, 700 ms sau xuống dòng; chỉnh được).
- Nhân bản giọng có thể bị lạm dụng: chỉ dùng giọng bạn có quyền sử dụng và nên ghi rõ đây là âm thanh tổng hợp.

## Nguồn tham khảo và ghi công

DongLao-TTS xây dựng trên các dự án sau, hãy ghi công khi sử dụng:

- **Pocket TTS** (Kyutai, MIT): kiến trúc transformer nhân quả + flow head trên latent liên tục, các module streaming và công thức teacher/student (chưng cất theo độ sâu, bake CFG). https://github.com/kyutai-labs/pocket-tts
- **CuteTTS** (OPPO, Apache-2.0): audio VAE 64 chiều, encoder của nó là encoder đóng băng của codec. https://huggingface.co/OPPOer/CuteTTS (các lớp VAE dẫn xuất từ Descript Audio Codec, MIT).
- **Lagrangian Self Distillation** (arXiv 2505.18825), **Polar Express** (arXiv 2505.16932, dùng trong optimizer Muon), **SimpleMLPAdaLN** (arXiv 2406.11838), **RoPE** (arXiv 2104.09864).
- **sea-g2p** (Apache-2.0): front end phiên âm Việt + Anh. **ggml** (MIT): runtime C++ trên CPU.
- Dữ liệu huấn luyện: [DongLaoAudio-Vi-5000h](https://huggingface.co/datasets/DongLao/DongLaoAudio-Vi-5000h) (Apache-2.0), [DongLaoAudio-Vi-En-2000h](https://huggingface.co/datasets/DongLao/DongLaoAudio-Vi-En-2000h) (CC BY 4.0), [HiFiTTS-2](https://huggingface.co/datasets/nvidia/hifitts-2) (CC BY 4.0, [arXiv 2506.04152](https://arxiv.org/abs/2506.04152)).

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
