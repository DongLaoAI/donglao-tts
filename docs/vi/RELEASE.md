[English](../RELEASE.md) | **Tiếng Việt**

# Phát hành (dành cho người bảo trì)

## Weights → Hugging Face (mỗi định dạng một repo)
```bash
scripts/export_formats.sh weights/v1                  # thêm onnx/ và gguf/ cạnh pytorch/ (chỉ student)
python scripts/prepare_hf.py --owner TEN_HF_CUA_BAN   # tạo hf_release/<repo>/ kèm README.md (tiếng Việt, card mặc định) + README.en.md (tiếng Anh) cho từng repo
```
Xem lại các card trong `hf_release/*/README*.md` (nội dung giấy phép, các liên kết), rồi:
```bash
pip install -U huggingface_hub && huggingface-cli login
PRIVATE=1 hf_release/upload.sh          # lần đầu để repo riêng tư; bỏ PRIVATE để công khai
```
Các repo (đặt tên `<base>-<hậu tố>`, xem `src/donglaotts/hub.py`):

| repo | nội dung thư mục |
|---|---|
| `DongLao-TTS-v1` | `student/` `teacher/` (`model.safetensors`, `model.bf16.safetensors`, `config.yaml`, `checkpoint.pt`), `codec/`, `phonemes.json`, `release.json` |
| `DongLao-TTS-v1-onnx` | các file `.onnx` + `.weights`, `constants.npz`, `vocab.json`, `config.json` |
| `DongLao-TTS-v1-f32-gguf`, `-f16-gguf`, `-q8_0-gguf` | `student-<độ chính xác>.gguf`, `phonemes.json` |

Model card sinh từ `hf/*.md` và `hf/partials/*.md` (các mục tốc độ, chất lượng, giấy phép dùng chung). Hãy sửa ở đó, không sửa trong `hf_release/`.
File âm thanh mẫu (`hf/samples/`, phát trực tiếp trong card) do `python scripts/make_samples.py` tạo (đoạn giọng mẫu lấy từ tập huấn luyện, chấm bằng UTMOS, Whisper và ReDimNet2); bảng tốc độ do `scripts/bench.py` đo (kết quả thô trong `docs/bench/`). Khi đổi mô hình hãy chạy lại cả hai và cập nhật `hf/partials/speed.*.md`.
`prepare_hf.py` dùng hard link (không tốn thêm dung lượng đĩa) và không upload gì. Các thư mục staged nạp được ngay
(`DongLaoTTS.from_pretrained("hf_release/DongLao-TTS-v1")`).
Hãy dựng lại toàn bộ mỗi khi checkpoint thay đổi. Số tốc độ và chất lượng trong `hf/partials/` là số đo của bản phát hành này (`scripts/bench.py`,
`cpp/tools/eval_quality.py`): cần đo lại và cập nhật khi có mô hình mới.

## Gói → PyPI
```bash
make build                                  # dist/*.whl + dist/*.tar.gz, twine check
uv publish --token $PYPI_TOKEN              # hoặc: twine upload dist/*
```
Tăng `version` trong `pyproject.toml` và `src/donglaotts/__init__.py`, cập nhật `CHANGELOG.md`, gắn tag `vX.Y.Z`.
Workflow GitHub `.github/workflows/release.yml` phát hành khi có tag bằng PyPI Trusted Publishing (cấu hình một lần trên pypi.org).

## Trước khi công bố: các quyết định chỉ chủ sở hữu mới đưa ra được
1. Dòng chủ bản quyền trong `LICENSE` (hiện vẫn là "DongLao-TTS contributors"). Giấy phép weights (MIT) và tên GitHub (DongLao) đã quyết định.
2. Xác nhận lại tên gói `donglaotts` còn trống trên PyPI.
