**Tiếng Việt** | [English](CONTRIBUTING.en.md)

# Đóng góp

```bash
git clone https://github.com/DongLaoAI/donglao-tts && cd donglao-tts
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
make check        # ruff + pytest
```

- Giữ mã nhỏ gọn, có type; chạy `make fmt` trước khi commit.
- Test nằm trong `tests/`; các test cần weights sẽ bị bỏ qua nếu không có `weights/v1`.
- Thay đổi lớn (kiến trúc mới, định dạng dữ liệu mới): hãy mở issue trước. Mỗi thế hệ mô hình mới có `configs/`
  và thư mục release riêng (`weights/v2`...) thay vì thay đổi hành vi của v1.
- Tài liệu và README có cả bản tiếng Anh (mặc định) và tiếng Việt: khi sửa một bản, hãy cập nhật bản còn lại.
- Không commit weights, audio hay dataset.
