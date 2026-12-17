[English](../ARCHITECTURE.md) | **Tiếng Việt**

# Kiến trúc

```
giọng mẫu ──codec.encode──► latent giọng [T,64] ─┐
văn bản ──sea-g2p──► id phoneme ─────────────────┼─► transformer nhân quả ─► hidden ─► flow head (LSD) ─► latent kế tiếp
                                                 │      (có KV cache, streaming)          └► EOS head
latent [N,64] @12,5 Hz ──codec.decode──► waveform 24 kHz
```

- **Codec** (`src/donglaotts/codec`): đóng băng. Encoder VAE của CuteTTS → latent 64 chiều ở 12,5 Hz; decoder 768 kênh đã chưng cất → 24 kHz.
- **Backbone** (`models/flow_lm.py`, `modules/`): transformer nhân quả, d_model 512 (teacher 24 lớp, student 6 lớp). Đầu vào = latent giọng, embedding phoneme, rồi các latent đã sinh.
- **Flow head**: AdaLN-MLP (512 × 6) huấn luyện bằng Lagrangian Self Distillation; lấy mẫu một latent trong vài bước; `temperature` điều chỉnh nhiễu.
- **EOS head**: BCE; việc sinh dừng sau `eos_countdown` khung kể từ khi logit vượt `eos_threshold` (các runtime giữ 2 khung: 3 khung sau lời nói chỉ là tạp âm decoder, nghe như tiếng xì, dù cấu hình đã phát hành ghi 4).
- **Văn bản**: phoneme từ sea-g2p (73 ký hiệu, Việt + Anh theo từng từ). Không có speaker embedding: giọng chỉ là ≤ 5 giây của giọng mẫu (cắt ở chỗ ngắt nghỉ).
- **Classifier-free guidance**: teacher huấn luyện với dropout text/giọng 20% và lấy mẫu ở CFG 2,0; student được chưng cất từ teacher có guidance và lấy mẫu ở CFG 1,0 (một nửa chi phí tính toán).

Cấu trúc thư mục:

```
src/donglaotts/
  inference.py  cli.py  export.py  hub.py  text.py  audio.py  phoneme.py   API cho người dùng
  codec/  models/  modules/                                                các mạng
  data/        align, pack, phonemize                                      xây dựng dataset
  training/    vòng huấn luyện, loader, optimizer, chưng cất               huấn luyện
  onnx/        xuất ONNX + runtime CPU (không cần PyTorch khi chạy)
  serve/       ứng dụng FastAPI + giao diện web (static/index.html)
  config/      teacher.yaml / student.yaml dựng sẵn
configs/train/ công thức huấn luyện   scripts/ tiện ích   examples/ ví dụ chạy được   cpp/ runtime ggml (GGUF)   hf/ model card các repo HF
```

Mở rộng: một thế hệ mô hình mới = `config/*.yaml` mới (+ mã mô hình trong `models/`) và thư mục release mới; codec, quy trình dữ liệu và server
không phụ thuộc mô hình miễn là mô hình có `generate(...)`.

## Nguồn tham khảo
Pocket TTS (Kyutai, https://github.com/kyutai-labs/pocket-tts, MIT): thiết kế backbone / flow head / streaming và công thức teacher-student.
CuteTTS (OPPO, https://huggingface.co/OPPOer/CuteTTS, Apache-2.0): encoder VAE 64 chiều. Lagrangian Self Distillation: arXiv 2505.18825.
