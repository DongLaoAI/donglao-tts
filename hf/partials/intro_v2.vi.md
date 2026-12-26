## Giới thiệu

**DongLao-TTS v2** đọc văn bản bằng **giọng của một bản ghi âm tham chiếu**, không cần huấn luyện lại. Hỗ trợ **tiếng Việt,
tiếng Anh và câu trộn Việt-Anh**.

v2 là v1 cộng thêm **speaker embedding** (256 chiều, CuteTTS) tính trên cả đoạn tham chiếu, được dùng ở backbone và flow head. Codec,
phoneme và kích thước mô hình giữ như v1: *student* 6 lớp (mặc định) và *teacher* 24 lớp (chỉ có bản PyTorch).

Trên benchmark Seed-TTS-Eval tiếng Anh, v2 có **độ giống giọng tốt hơn v1**.

| | v1 | v2 |
|---|---|---|
| Mảng giọng | `[frames, 64]` | `[4 + frames, 64]`: speaker embedding, sau đó là latent của prompt |
| Đoạn tham chiếu | 5 giây đầu | prompt lấy từ 5 giây đầu, speaker embedding lấy từ cả đoạn (tối đa 30 giây) |
| Temperature / seed mặc định | 0.5 (student) / ngẫu nhiên | 0.5 / 42 |

File giọng lưu bằng v1 không dùng được với v2: hãy mã hóa lại bản ghi âm. Id giọng có sẵn dùng được cho cả hai.
Cần `donglaotts` 1.1.0 trở lên.
