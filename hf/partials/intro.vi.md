## Giới thiệu

**DongLao-TTS** đọc văn bản thành giọng nói theo **giọng của bất kỳ ai** chỉ từ một đoạn ghi âm mẫu khoảng 5 giây, không cần huấn luyện lại.
Hỗ trợ **tiếng Việt, tiếng Anh và câu trộn hai thứ tiếng** (ví dụ "Xin chào, let's start the meeting at nine").

- **Nhanh và nhẹ ngay trên CPU:** student chỉ **28,6M tham số**; bản ONNX/GGUF cho **TTFA (thời gian đến tiếng đầu tiên) chưa đến 50 ms** khi streaming, nhanh **gấp khoảng 18–28 lần thời gian thực** trên 4 luồng CPU và dùng **87–178 MiB RAM (GGUF)** hoặc khoảng **430 MiB (ONNX)**, không cần GPU (số đo và điều kiện đo: mục [Tốc độ](#tốc-độ)).
- **Hai mô hình:** *student* (nhẹ, nhanh, dùng mặc định) và *teacher* (chất lượng cao nhất).
- **Chạy ở nhiều nơi:** GPU hoặc CPU; có bản không cần PyTorch (ONNX, C++/GGUF), hỗ trợ streaming.
- **Tùy chọn 48 kHz:** đầu ra mặc định 24 kHz; bật thêm DongLao-AudioSR (CPU) để nhận âm thanh 48 kHz.
- **Mã nguồn đầy đủ** (huấn luyện, suy luận, REST API, giao diện web): https://github.com/DongLaoAI/donglao-tts
