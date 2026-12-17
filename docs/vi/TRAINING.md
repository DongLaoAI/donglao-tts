[English](../TRAINING.md) | **Tiếng Việt**

# Huấn luyện

Hai công thức trong `configs/train/` chính là công thức của các checkpoint đã phát hành. Chạy lại cùng lệnh sẽ tiếp tục từ checkpoint mới nhất.

```bash
donglaotts train configs/train/teacher.yaml                        # 1 GPU
torchrun --nproc-per-node 4 -m donglaotts.training.train configs/train/teacher.yaml   # nhiều GPU
donglaotts train configs/train/student.yaml                        # sau khi có teacher
```

| | teacher | student |
|---|---|---|
| số lớp / d_model / tham số | 24 / 512 / 85,2M | 6 / 512 / 28,6M |
| số bước | 400k | 200k |
| batch | 16 × 4 tích lũy × số GPU | như teacher |
| mục tiêu | loss flow LSD + EOS BCE, dropout text/giọng 20% (cho CFG) | hồi quy theo đầu ra có guidance của teacher (đã bake CFG 2,0); flow head và EOS head được sao chép và đóng băng |
| lr | 2e-4 (Muon + AdamW), cosine, EMA 0,999 | 4e-4, EMA 0,9999 |

- Bộ nhớ: batch 16 với `grad_accum_steps: 4` vừa một GPU 24–32 GB. GPU nhỏ hơn: giảm `batch_size`, tăng `grad_accum_steps` để giữ 64 dòng.
- Chất lượng teacher "bật lên" quanh bước 150–200k với lịch cosine: rút ngắn `max_steps` không cho ra cùng một mô hình.
- Student khởi tạo từ các lớp dưới và lớp trên của teacher (`distill_teacher_weights` nhận `model.safetensors` đã xuất hoặc `runs/teacher/checkpoint_*.pt`; dùng EMA).
- `run_dir` chứa checkpoint, log và mẫu nghe thử (`sample_freq`); loss validation ghi mỗi `valid_freq` bước.
- Fine-tune: công thức teacher huấn luyện từ đầu (v1 không có tùy chọn khởi tạo teacher từ weights đã phát hành). Student có thể khởi tạo từ weights có sẵn bằng `student_init_from`. Hãy coi fine-tune là chưa được kiểm thử và tự đánh giá trên dữ liệu của bạn.
- Xuất: `donglaotts export --teacher runs/teacher/checkpoint_00400000.pt --student runs/student/checkpoint_00200000.pt --out weights/mine`.

Chạy thử nhanh trước khi huấn luyện dài: sao chép một config, đặt `max_steps: 20`, `compile: false` và `model_overrides` với ít lớp hơn.
